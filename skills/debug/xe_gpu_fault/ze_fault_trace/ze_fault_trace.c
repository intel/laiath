// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

/* ze_fault_trace: Level Zero USM-allocation + kernel-launch recorder for GPU page-fault attribution.
 *
 * Why: the xe kernel log gives only "Faulted Address: 0x..." (a GPU VA) plus the pid; it names no buffer and no
 * kernel. A USM pointer equals its GPU VA, so logging every allocation (ptr, size, kind) and every kernel launch
 * (name + the pointer-looking words of its arguments) lets xe_fault.py map the VA to a buffer and a kernel.
 *
 * How: loaded with LD_PRELOAD into the app; the constructor registers callbacks on the Level Zero *tracing layer*
 * (ZE_ENABLE_TRACING_LAYER=1). A plain symbol override does not work: the SYCL runtime dlopen()s libze_loader.
 *
 * Output: JSONL, one event per line, appended with write(2) (survives a crash). ZE_FAULT_TRACE_OUT is the path
 * (default ./ze_fault_trace.<pid>.jsonl). When the file passes ZE_FAULT_TRACE_MAX_MB (default 256) it is renamed to
 * <path>.1 and a new file starts with the header and every live allocation re-emitted, so a long run keeps the
 * newest launches and a complete allocation table. ZE_FAULT_TRACE_LAUNCH=0 records allocations only.
 *
 * Build: gcc -shared -fPIC -O1 ze_fault_trace.c -o ze_fault_trace.so -lze_loader -ldl -lpthread
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <level_zero/ze_api.h>
#include <level_zero/layers/zel_tracing_api.h>
#include <level_zero/layers/zel_tracing_register_cb.h>

#define MAX_ARG_WORDS 64
#define MAX_ARGS 32
#define ARG_BLOB_MAX 512

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_fd = -1;
static char g_path[512];
static size_t g_bytes, g_cap = (size_t)256 << 20;
static int g_launch = 1;
static char g_hdr[1536]; static int g_hdr_n;  /* header line, re-emitted first in every rotated file */

/* ---- live allocation table (open addressing, ptr -> size/kind/dev), only to re-emit after rotation ---- */
typedef struct { uint64_t ptr, size; char kind; } alloc_t;
static alloc_t *g_al; static size_t g_al_cap, g_al_n;
static void al_put(uint64_t p, uint64_t sz, char k);
static void al_grow(void) {
  alloc_t *old = g_al; size_t oc = g_al_cap;
  g_al_cap = oc ? oc * 2 : 1024; g_al = calloc(g_al_cap, sizeof(alloc_t)); g_al_n = 0;
  for (size_t i = 0; i < oc; i++) if (old[i].ptr && old[i].ptr != 1) al_put(old[i].ptr, old[i].size, old[i].kind);
  free(old);
}
static void al_put(uint64_t p, uint64_t sz, char k) {
  if (!p) return;
  if (g_al_n * 2 >= g_al_cap) al_grow();
  size_t i = (p >> 4) * 0x9E3779B97F4A7C15ull % g_al_cap;
  while (g_al[i].ptr && g_al[i].ptr != 1 && g_al[i].ptr != p) i = (i + 1) % g_al_cap;
  if (!g_al[i].ptr || g_al[i].ptr == 1) g_al_n++;
  g_al[i].ptr = p; g_al[i].size = sz; g_al[i].kind = k;
}
static void al_del(uint64_t p) {
  if (!g_al_cap) return;
  size_t i = (p >> 4) * 0x9E3779B97F4A7C15ull % g_al_cap;
  for (size_t n = 0; n < g_al_cap && g_al[i].ptr; n++, i = (i + 1) % g_al_cap)
    if (g_al[i].ptr == p) { g_al[i].ptr = 1; return; }  /* tombstone */
}

/* ---- kernel handle -> name, and the arguments set so far ---- */
typedef struct { void *h; char name[160]; int nargs; uint32_t sz[MAX_ARGS]; uint64_t val[MAX_ARGS][ARG_BLOB_MAX / 8]; uint32_t nw[MAX_ARGS]; } kern_t;
static kern_t *g_k; static size_t g_k_n, g_k_cap;
static kern_t *kern_get(void *h, int create) {
  for (size_t i = 0; i < g_k_n; i++) if (g_k[i].h == h) return &g_k[i];
  if (!create) return NULL;
  if (g_k_n == g_k_cap) { g_k_cap = g_k_cap ? g_k_cap * 2 : 256; g_k = realloc(g_k, g_k_cap * sizeof(kern_t)); }
  kern_t *k = &g_k[g_k_n++]; memset(k, 0, sizeof *k); k->h = h; return k;
}

static uint64_t now_ns(void) { struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec; }
static long tid(void) { return syscall(SYS_gettid); }

static void emit_raw(const char *s, size_t n) {
  if (g_fd < 0) return;
  if (g_bytes + n > g_cap) {  /* rotate: keep newest */
    char old[sizeof g_path + 4]; snprintf(old, sizeof old, "%s.1", g_path);
    close(g_fd); rename(g_path, old);
    g_fd = open(g_path, O_WRONLY | O_CREAT | O_TRUNC | O_APPEND, 0644); g_bytes = 0;
    if (g_fd >= 0 && g_hdr_n > 0 && write(g_fd, g_hdr, g_hdr_n) == g_hdr_n) g_bytes += g_hdr_n;
    char b[256]; int m = snprintf(b, sizeof b, "{\"ev\":\"rotate\",\"t\":%llu}\n", (unsigned long long)now_ns());
    if (g_fd >= 0 && write(g_fd, b, m) == m) g_bytes += m;
    for (size_t i = 0; i < g_al_cap; i++) if (g_al[i].ptr > 1) {
      m = snprintf(b, sizeof b, "{\"ev\":\"alloc\",\"t\":%llu,\"kind\":\"%c\",\"ptr\":\"0x%llx\",\"size\":%llu,\"replay\":1}\n",
                   (unsigned long long)now_ns(), g_al[i].kind, (unsigned long long)g_al[i].ptr, (unsigned long long)g_al[i].size);
      if (g_fd >= 0 && write(g_fd, b, m) == m) g_bytes += m;
    }
  }
  if (g_fd >= 0 && write(g_fd, s, n) == (ssize_t)n) g_bytes += n;
}

static void on_alloc(char kind, void *pptr, size_t size, ze_result_t r) {
  if (r != ZE_RESULT_SUCCESS || !pptr) return;
  uint64_t p = (uint64_t)(uintptr_t)*(void **)pptr; char b[256];
  pthread_mutex_lock(&g_mu); al_put(p, size, kind);
  int n = snprintf(b, sizeof b, "{\"ev\":\"alloc\",\"t\":%llu,\"tid\":%ld,\"kind\":\"%c\",\"ptr\":\"0x%llx\",\"size\":%llu}\n",
                   (unsigned long long)now_ns(), tid(), kind, (unsigned long long)p, (unsigned long long)size);
  emit_raw(b, n); pthread_mutex_unlock(&g_mu);
}
static void cb_alloc_dev(ze_mem_alloc_device_params_t *p, ze_result_t r, void *u, void **iu) { (void)u; (void)iu; on_alloc('d', *p->ppptr, *p->psize, r); }
static void cb_alloc_host(ze_mem_alloc_host_params_t *p, ze_result_t r, void *u, void **iu) { (void)u; (void)iu; on_alloc('h', *p->ppptr, *p->psize, r); }
static void cb_alloc_shared(ze_mem_alloc_shared_params_t *p, ze_result_t r, void *u, void **iu) { (void)u; (void)iu; on_alloc('s', *p->ppptr, *p->psize, r); }

static void on_free(void *ptr) {
  char b[128]; uint64_t p = (uint64_t)(uintptr_t)ptr;
  pthread_mutex_lock(&g_mu); al_del(p);
  int n = snprintf(b, sizeof b, "{\"ev\":\"free\",\"t\":%llu,\"tid\":%ld,\"ptr\":\"0x%llx\"}\n", (unsigned long long)now_ns(), tid(), (unsigned long long)p);
  emit_raw(b, n); pthread_mutex_unlock(&g_mu);
}
static void cb_free(ze_mem_free_params_t *p, ze_result_t r, void *u, void **iu) { (void)r; (void)u; (void)iu; on_free(*p->pptr); }
static void cb_free_ext(ze_mem_free_ext_params_t *p, ze_result_t r, void *u, void **iu) { (void)r; (void)u; (void)iu; on_free(*p->pptr); }

static void cb_kernel_create(ze_kernel_create_params_t *p, ze_result_t r, void *u, void **iu) {
  (void)u; (void)iu; if (r != ZE_RESULT_SUCCESS) return;
  const ze_kernel_desc_t *d = *p->pdesc; ze_kernel_handle_t h = **p->pphKernel;
  pthread_mutex_lock(&g_mu); kern_t *k = kern_get(h, 1); k->nargs = 0;
  snprintf(k->name, sizeof k->name, "%s", d && d->pKernelName ? d->pKernelName : "?");
  pthread_mutex_unlock(&g_mu);
}
static void cb_set_arg(ze_kernel_set_argument_value_params_t *p, ze_result_t r, void *u, void **iu) {
  (void)r; (void)u; (void)iu;
  uint32_t idx = *p->pargIndex; size_t sz = *p->pargSize; const void *v = *p->ppArgValue;
  if (idx >= MAX_ARGS) return;
  pthread_mutex_lock(&g_mu); kern_t *k = kern_get(*p->phKernel, 1);
  if ((int)idx >= k->nargs) k->nargs = idx + 1;
  k->sz[idx] = (uint32_t)sz; k->nw[idx] = 0;
  if (v && sz >= 8 && sz <= ARG_BLOB_MAX) {  /* pointer arg (8 bytes) or a SYCL captured-lambda blob: copy aligned words */
    uint32_t nw = (uint32_t)(sz / 8); const uint8_t *s = v;
    for (uint32_t i = 0; i < nw; i++) memcpy(&k->val[idx][i], s + 8 * i, 8);
    k->nw[idx] = nw;
  }
  pthread_mutex_unlock(&g_mu);
}

static void emit_launch(void *cl, void *kh, const ze_group_count_t *g, void **direct, uint32_t ndirect) {
  if (!g_launch) return;
  char *b = malloc(32768); if (!b) return; size_t n = 0, cap = 32768;
  pthread_mutex_lock(&g_mu);
  kern_t *k = kern_get(kh, 0);
  n += snprintf(b + n, cap - n, "{\"ev\":\"launch\",\"t\":%llu,\"tid\":%ld,\"cl\":\"%p\",\"kernel\":\"%s\",\"groups\":[%u,%u,%u],\"args\":[",
                (unsigned long long)now_ns(), tid(), cl, k ? k->name : "?", g ? g->groupCountX : 0, g ? g->groupCountY : 0, g ? g->groupCountZ : 0);
  int words = 0, first = 1;
  if (direct) {  /* zeCommandListAppendLaunchKernelWithArguments: values come with the call, one pointer per argument */
    for (uint32_t i = 0; i < ndirect && i < MAX_ARGS; i++) {
      uintptr_t a = (uintptr_t)direct[i]; uint64_t w;
      if (!a || (a & 0xfff) > 0xff8) continue;  /* never read across a page end: the value may be shorter than 8 bytes */
      memcpy(&w, (void *)a, 8); if (w < 0x10000 || words >= MAX_ARG_WORDS) continue;
      n += snprintf(b + n, cap - n, "%s{\"i\":%u,\"size\":8,\"w\":[\"0x%llx\"]}", first ? "" : ",", i, (unsigned long long)w); first = 0; words++;
    }
  }
  for (int i = 0; !direct && k && i < k->nargs; i++) {
    if (!k->nw[i]) continue;
    n += snprintf(b + n, cap - n, "%s{\"i\":%d,\"size\":%u,\"w\":[", first ? "" : ",", i, k->sz[i]); first = 0;
    for (uint32_t j = 0; j < k->nw[i] && words < MAX_ARG_WORDS; j++) {
      uint64_t w = k->val[i][j]; if (w < 0x10000) continue;  /* small ints are not pointers */
      n += snprintf(b + n, cap - n, "%s\"0x%llx\"", j ? "," : "", (unsigned long long)w); words++;
    }
    n += snprintf(b + n, cap - n, "]}");
  }
  n += snprintf(b + n, cap - n, "]}\n");
  emit_raw(b, n); pthread_mutex_unlock(&g_mu); free(b);
}
static void cb_launch(ze_command_list_append_launch_kernel_params_t *p, ze_result_t r, void *u, void **iu) {
  (void)r; (void)u; (void)iu; emit_launch(*p->phCommandList, *p->phKernel, *p->ppLaunchFuncArgs, NULL, 0);
}
static void cb_launch_generic(void *params, ze_result_t r, void *u, void **iu) {  /* WithParameters/Indirect: (phCommandList, phKernel) lead every variant */
  (void)r; (void)u; (void)iu; void **f = params; emit_launch(*(void **)f[0], *(void **)f[1], NULL, NULL, 0);
}
static void cb_launch_args(ze_command_list_append_launch_kernel_with_arguments_params_t *p, ze_result_t r, void *u, void **iu) {
  (void)r; (void)u; (void)iu;
  ze_kernel_properties_t kp = {ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES, NULL}; uint32_t na = 0;
  if (zeKernelGetProperties(*p->phKernel, &kp) == ZE_RESULT_SUCCESS) na = kp.numKernelArgs;
  emit_launch(*p->phCommandList, *p->phKernel, p->pgroupCounts, *p->ppArguments, na);
}
static void cb_exec(ze_command_queue_execute_command_lists_params_t *p, ze_result_t r, void *u, void **iu) {
  (void)r; (void)u; (void)iu; char b[1024]; size_t n = 0; uint32_t cnt = *p->pnumCommandLists;
  n += snprintf(b + n, sizeof b - n, "{\"ev\":\"exec\",\"t\":%llu,\"tid\":%ld,\"cl\":[", (unsigned long long)now_ns(), tid());
  for (uint32_t i = 0; i < cnt && i < 16; i++) n += snprintf(b + n, sizeof b - n, "%s\"%p\"", i ? "," : "", (*p->pphCommandLists)[i]);
  n += snprintf(b + n, sizeof b - n, "]}\n");
  pthread_mutex_lock(&g_mu); emit_raw(b, n); pthread_mutex_unlock(&g_mu);
}

static void header(void) {
  char comm[64] = "?", exe[256] = "?", nspid[256] = "", line[512], b[1536];
  FILE *f = fopen("/proc/self/comm", "r"); if (f) { if (fgets(comm, sizeof comm, f)) comm[strcspn(comm, "\n")] = 0; fclose(f); }
  ssize_t m = readlink("/proc/self/exe", exe, sizeof exe - 1); if (m > 0) exe[m] = 0;
  f = fopen("/proc/self/status", "r");
  if (f) { while (fgets(line, sizeof line, f)) if (!strncmp(line, "NSpid:", 6)) { const char *v = line + 6; while (*v == ' ' || *v == '\t') v++; snprintf(nspid, sizeof nspid, "%.200s", v); nspid[strcspn(nspid, "\n")] = 0; } fclose(f); }
  char pidns[64] = ""; m = readlink("/proc/self/ns/pid", pidns, sizeof pidns - 1); if (m > 0) pidns[m] = 0;
  int n = snprintf(b, sizeof b, "{\"ev\":\"hdr\",\"t\":%llu,\"pid\":%d,\"nspid\":\"%s\",\"pidns\":\"%s\",\"comm\":\"%s\",\"exe\":\"%s\",\"schema\":1}\n",
                   (unsigned long long)now_ns(), getpid(), nspid, pidns, comm, exe);
  memcpy(g_hdr, b, n); g_hdr_n = n;
  emit_raw(b, n);
}

__attribute__((constructor)) static void ze_fault_trace_init(void) {
  const char *o = getenv("ZE_FAULT_TRACE_OUT"), *mb = getenv("ZE_FAULT_TRACE_MAX_MB"), *l = getenv("ZE_FAULT_TRACE_LAUNCH");
  if (mb && atoi(mb) > 0) g_cap = (size_t)atoi(mb) << 20;
  if (l && !strcmp(l, "0")) g_launch = 0;
  if (o && *o) snprintf(g_path, sizeof g_path, "%s", o); else snprintf(g_path, sizeof g_path, "ze_fault_trace.%d.jsonl", getpid());
  g_fd = open(g_path, O_WRONLY | O_CREAT | O_TRUNC | O_APPEND, 0644);
  if (g_fd < 0) return;
  if (zeInit(0) != ZE_RESULT_SUCCESS) return;
  zel_tracer_desc_t d = {ZEL_STRUCTURE_TYPE_TRACER_DESC, NULL, NULL}; zel_tracer_handle_t t = NULL;
  if (zelTracerCreate(&d, &t) != ZE_RESULT_SUCCESS) { dprintf(2, "[ze_fault_trace] zelTracerCreate failed: set ZE_ENABLE_TRACING_LAYER=1\n"); return; }
  header();
  zelTracerMemAllocDeviceRegisterCallback(t, ZEL_REGISTER_EPILOGUE, cb_alloc_dev);
  zelTracerMemAllocHostRegisterCallback(t, ZEL_REGISTER_EPILOGUE, cb_alloc_host);
  zelTracerMemAllocSharedRegisterCallback(t, ZEL_REGISTER_EPILOGUE, cb_alloc_shared);
  zelTracerMemFreeRegisterCallback(t, ZEL_REGISTER_PROLOGUE, cb_free);
  zelTracerMemFreeExtRegisterCallback(t, ZEL_REGISTER_PROLOGUE, cb_free_ext);
  zelTracerKernelCreateRegisterCallback(t, ZEL_REGISTER_EPILOGUE, cb_kernel_create);
  zelTracerKernelSetArgumentValueRegisterCallback(t, ZEL_REGISTER_PROLOGUE, cb_set_arg);
  zelTracerCommandListAppendLaunchKernelRegisterCallback(t, ZEL_REGISTER_PROLOGUE, cb_launch);
  zelTracerCommandListAppendLaunchKernelWithParametersRegisterCallback(t, ZEL_REGISTER_PROLOGUE, (ze_pfnCommandListAppendLaunchKernelWithParametersCb_t)cb_launch_generic);
  zelTracerCommandListAppendLaunchKernelWithArgumentsRegisterCallback(t, ZEL_REGISTER_PROLOGUE, (ze_pfnCommandListAppendLaunchKernelWithArgumentsCb_t)cb_launch_args);
  zelTracerCommandListAppendLaunchKernelIndirectRegisterCallback(t, ZEL_REGISTER_PROLOGUE, (ze_pfnCommandListAppendLaunchKernelIndirectCb_t)cb_launch_generic);
  zelTracerCommandQueueExecuteCommandListsRegisterCallback(t, ZEL_REGISTER_PROLOGUE, cb_exec);
  zelTracerSetEnabled(t, 1);
}
