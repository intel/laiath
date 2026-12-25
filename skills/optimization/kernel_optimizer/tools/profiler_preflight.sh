#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# profiler_preflight.sh -- read-only check of what GPU profiling can work on this host.
#
#   bash tools/profiler_preflight.sh [--card N] [--oneapi <setvars.sh>] [--no-gpu]
#                                    [--collect <probe.exe> --result-dir <dir> [--ze-mask <idx>]] [-h]
#
# Run it on the execution host (inside the container when the run uses one) BEFORE
# a kernel_optimizer run, or let director_agent run it (step 2.8). By default it
# changes nothing and writes no file: no sysctl writes, no package installs. It
# reads /proc, /sys and /dev, looks tools and libraries up (after sourcing oneAPI
# in a subshell), runs `ldd` on the metrics library, and, unless --no-gpu, runs
# `vtune-lite --metric-list` (a listing) under a timeout. It never uses the VTune
# self-checker (it crashes in slim containers without lsmod).
# --collect runs ONE real tiny VTune gpu-hotspots collection (characterization-mode
# =overview) and one source-analysis stall-sampling collection on <probe.exe> (e.g.
# tools/bw_probe/bw_probe.exe), with -knob target-gpu=<the dGPU> when the host has
# more than one Intel GPU, writing results only under <dir> -- the only evidence
# that counters really work. Level full = both succeed (overview with XVE columns).
# Measured on a B70 host: overview, instruction-count and stall-sampling work,
# characterization-mode=full-compute fails -- compute-extended / full-compute are
# not part of the full test.
#
# Output, one line per item:
#   PREFLIGHT OK|MISSING|WARN|INFO <item>: <detail>
#     FIX: <command a user with sudo / docker rights runs>   (MISSING / WARN only)
# and at the end:
#   PREFLIGHT_EXPECTED_LEVEL=full|stall_asm|none   (inferred, see the table below)
#   PREFLIGHT_MISSING=<n>
#
# Profiler levels (kernel_optimizer profiler_level; director_agent's probe decides
# the real level with one collection on a probe exe -- this table is an inference
# from the profiling skill and past runs, TO BE VERIFIED on hardware item by item):
#   level / data                     needs                                         does not need
#   stall_asm (stall sampling + asm) nothing: VTune source-analysis stall          every item below
#                                    sampling ran with rc=0 in an unconfigured
#                                    container; asm comes from ocloc offline
#   full via VTune (overview: XVE    (1) dev.xe.observation_paranoid=0 (the only   vtune-lite,
#   active/stall/idle, DRAM/L3 BW;       sudo item measured as needed on B70)       intel-metrics-library,
#   + stall sampling)                (2) a loadable libigdmd.so (intel-metrics-     --privileged for
#                                        discovery) and libdrm.so.2 in the          overview (measured)
#                                        container: VTune failed with "neither
#                                        libigdmd.so nor libmd.so was found"
#                                        without them
#                                    (3) -knob target-gpu=<dGPU BDF> when an iGPU
#                                        is present ("Unable to collect the
#                                        specified metric set on 0:4:0.0" otherwise)
#                                    (4) maybe, for other metric sets: the profiled
#                                        process privileged (docker exec
#                                        --privileged, or CAP_PERFMON + /dev/dri)
#   full via vtune-lite (no VTune)   (1) + (2) + intel-metrics-library + a         VTune
#                                    vtune-lite build (+ (4) in a container)
#   kernel.yama.ptrace_scope=0       probably not needed (VTune launches the app,
#                                    it does not attach); unconfirmed
#   clock lock                       not a profiling prerequisite; it only lowers
#                                    timing noise (unlocked runs use the noise gate)
# Minimum measured for full on a B70 container host: `sudo sysctl -w
# dev.xe.observation_paranoid=0`, the metrics-discovery + libdrm packages in the
# container, and -knob target-gpu=<dGPU> on a host with an iGPU.

CARD=""
SETVARS="${ONEAPI_ROOT:-/opt/intel/oneapi}/setvars.sh"
PROBE_GPU=1
COLLECT_EXE=""
RESULT_DIR=""
ZE_MASK=""
while [ $# -gt 0 ]; do
  case "$1" in
    --card) CARD="$2"; shift 2 ;;
    --oneapi) SETVARS="$2"; shift 2 ;;
    --no-gpu) PROBE_GPU=0; shift ;;
    --collect) COLLECT_EXE="$2"; shift 2 ;;
    --result-dir) RESULT_DIR="$2"; shift 2 ;;
    --ze-mask) ZE_MASK="$2"; shift 2 ;;
    -h|--help) sed -n '2,56p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1 (see -h)" >&2; exit 2 ;;
  esac
done

if [ -n "$COLLECT_EXE" ] && [ -z "$RESULT_DIR" ]; then
  echo "--collect needs --result-dir <dir> (the only place this script writes)" >&2; exit 2
fi

MISSING=0
line() {  # line <status> <item> <detail> [fix]
  printf 'PREFLIGHT %s %s: %s\n' "$1" "$2" "$3"
  if [ -n "${4:-}" ]; then printf '  FIX: %s\n' "$4"; fi
  if [ "$1" = "MISSING" ]; then MISSING=$((MISSING + 1)); fi
}
readf() { [ -r "$1" ] && tr -d '\n' < "$1" 2>/dev/null; }

# ---- host / container ------------------------------------------------------------
line INFO kernel "$(uname -r 2>/dev/null)"
IN_CONTAINER=0
if [ -f /.dockerenv ] || [ -f /run/.containerenv ] || grep -qaE 'docker|containerd|kubepods|lxc' /proc/1/cgroup 2>/dev/null; then
  IN_CONTAINER=1
fi
CAPEFF=$(awk '/^CapEff:/ {print $2}' /proc/self/status 2>/dev/null)
CAP_OK=0
PRIVILEGED=0
if [ -n "$CAPEFF" ]; then
  CAPV=$((16#$CAPEFF))
  if [ $(( (CAPV >> 38) & 1 )) -eq 1 ] || [ $(( (CAPV >> 21) & 1 )) -eq 1 ]; then CAP_OK=1; fi
  if [ $(( CAPV & 0x3fffffffff )) -eq $((0x3fffffffff)) ]; then PRIVILEGED=1; fi
fi
if [ "$IN_CONTAINER" = 1 ]; then
  if [ "$PRIVILEGED" = 1 ]; then
    line OK container "inside a container with all capabilities (privileged; CapEff=$CAPEFF)"
  elif [ "$CAP_OK" = 1 ]; then
    line OK container "inside a container with CAP_PERFMON or CAP_SYS_ADMIN (CapEff=$CAPEFF)"
  else
    line MISSING container "inside a container without CAP_PERFMON / CAP_SYS_ADMIN (CapEff=$CAPEFF): the profiled process cannot open the GPU observation stream (full level)" \
      "run only the profiled process privileged: docker exec --privileged <container> <cmd>; or recreate the container with --privileged, or --cap-add PERFMON --device /dev/dri"
  fi
else
  line INFO container "not in a container (CapEff=${CAPEFF:-?}); observation access depends on the sysctls below"
fi

# ---- GPU devices -----------------------------------------------------------------
XE=0; I915=0; CARDS=""
for c in /sys/class/drm/card[0-9]*; do
  case "$c" in *-*) continue ;; esac
  [ -e "$c/device/vendor" ] || continue
  n=${c##*/card}
  if [ -n "$CARD" ] && [ "$n" != "$CARD" ]; then continue; fi
  [ "$(readf "$c/device/vendor")" = "0x8086" ] || continue
  drv=$(basename "$(readlink -f "$c/device/driver" 2>/dev/null)" 2>/dev/null)
  dev=$(readf "$c/device/device")
  CARDS="$CARDS $n"
  case "$drv" in xe) XE=1 ;; i915) I915=1 ;; esac
  line INFO "card$n" "Intel device $dev, driver ${drv:-unknown}"
done
[ -n "$CARDS" ] || line WARN gpu "no Intel GPU found under /sys/class/drm${CARD:+ (card $CARD)}"
# Intel GPUs on the whole host (not only --card): with more than one adapter (a dGPU
# plus an iGPU, or several dGPUs) VTune's default target-gpu covers all of them and
# the collection fails; pass -knob target-gpu=<the profiled dGPU>.
NGPU=0; DGPU_BDF=""
for c in /sys/class/drm/card[0-9]*; do
  case "$c" in *-*) continue ;; esac
  [ "$(readf "$c/device/vendor")" = "0x8086" ] || continue
  NGPU=$((NGPU + 1))
  bdf=$(basename "$(readlink -f "$c/device" 2>/dev/null)")
  n=${c##*/card}
  bus=${bdf#*:}; bus=${bus%%:*}
  # The iGPU sits on bus 00; the profiled dGPU is --card, else the first non-00 bus.
  if [ -n "$CARD" ]; then [ "$n" = "$CARD" ] && DGPU_BDF="$bdf"
  elif [ -z "$DGPU_BDF" ] && [ "$bus" != "00" ]; then DGPU_BDF="$bdf"; fi
done
TARGET_GPU=""
if [ -n "$DGPU_BDF" ]; then
  # VTune writes the adapter as <domain>:<bus>:<dev>.<fn> without leading zeros (e.g. 0:4:0.0).
  d=${DGPU_BDF%%:*}; rest=${DGPU_BDF#*:}; b=${rest%%:*}; rest=${rest#*:}; dv=${rest%%.*}; fn=${rest#*.}
  TARGET_GPU="$((16#$d)):$((16#$b)):$((16#$dv)).$fn"
fi
if [ "$NGPU" -gt 1 ]; then
  line WARN target_gpu "$NGPU Intel GPU adapters on this host: VTune collections need -knob target-gpu=${TARGET_GPU:-<dGPU BDF>} (PCI $DGPU_BDF); check the spelling against 'vtune -help collect gpu-hotspots'" \
    "add -knob target-gpu=${TARGET_GPU:-<dGPU BDF>} to every vtune -collect gpu-hotspots command (verify_agent / director_agent do this)"
elif [ -n "$TARGET_GPU" ]; then
  line INFO target_gpu "one Intel GPU adapter ($DGPU_BDF); -knob target-gpu=$TARGET_GPU is optional"
fi
if ls /dev/dri/renderD* >/dev/null 2>&1; then
  RW=0
  for r in /dev/dri/renderD*; do [ -r "$r" ] && [ -w "$r" ] && RW=1; done
  if [ "$RW" = 1 ]; then line OK dev_dri "render nodes present and accessible"
  else line MISSING dev_dri "render nodes present but not readable/writable by $(id -un)" \
    "add the user to the render group (sudo usermod -aG render $(id -un)) or pass --device /dev/dri to the container"; fi
else
  line MISSING dev_dri "no /dev/dri/renderD* node (no GPU visible here)" "start the container with --device /dev/dri (or --privileged)"
fi

# ---- observation / perf sysctls ----------------------------------------------------
OBS_OK=0
if [ -r /proc/sys/dev/xe/observation_paranoid ]; then
  v=$(readf /proc/sys/dev/xe/observation_paranoid)
  if [ "$v" = 0 ]; then OBS_OK=1; line OK observation_paranoid "dev.xe.observation_paranoid=0"
  else line MISSING observation_paranoid "dev.xe.observation_paranoid=$v: per-kernel counters (VTune gpu-hotspots metric sets, vtune-lite -q) are refused" \
    "sudo sysctl -w dev.xe.observation_paranoid=0   (resets on reboot; persist via /etc/sysctl.d/ only after agreeing with the other users of a shared box)"; fi
elif [ "$XE" = 1 ]; then
  line WARN observation_paranoid "xe driver bound but /proc/sys/dev/xe/observation_paranoid is absent (older kernel?)" ""
fi
if [ -r /proc/sys/dev/i915/perf_stream_paranoid ]; then
  v=$(readf /proc/sys/dev/i915/perf_stream_paranoid)
  if [ "$v" = 0 ]; then OBS_OK=1; line OK perf_stream_paranoid "dev.i915.perf_stream_paranoid=0"
  elif [ "$I915" = 1 ]; then line MISSING perf_stream_paranoid "dev.i915.perf_stream_paranoid=$v" "sudo sysctl -w dev.i915.perf_stream_paranoid=0   (resets on reboot)"
  fi
fi
if [ -r /proc/sys/kernel/yama/ptrace_scope ]; then
  v=$(readf /proc/sys/kernel/yama/ptrace_scope)
  if [ "$v" = 0 ]; then line OK ptrace_scope "kernel.yama.ptrace_scope=0"
  else line WARN ptrace_scope "kernel.yama.ptrace_scope=$v: probably not needed (VTune launches the profiled app, it does not attach); set it only if the stall pass still fails after the items above" \
    "sudo sysctl -w kernel.yama.ptrace_scope=0   (only if needed; resets on reboot)"; fi
fi
[ -r /proc/sys/kernel/perf_event_paranoid ] && line INFO perf_event_paranoid "kernel.perf_event_paranoid=$(readf /proc/sys/kernel/perf_event_paranoid)"

# ---- tools (looked up after sourcing oneAPI in a subshell; nothing is executed) ----
TOOLS=$(bash -c '
  if [ -r "$1" ]; then source "$1" --force >/dev/null 2>&1 < /dev/null; fi
  for t in vtune ocloc vtune-lite unitrace; do printf "%s=%s\n" "$t" "$(command -v "$t" 2>/dev/null)"; done
' _ "$SETVARS" 2>/dev/null)
tool() { printf '%s\n' "$TOOLS" | sed -n "s/^$1=//p"; }
VTUNE=$(tool vtune); OCLOC=$(tool ocloc); VTL=$(tool vtune-lite)
[ -n "$VTL" ] || VTL=$(tool unitrace)
if [ -z "$VTL" ]; then
  for p in "${VTUNE_LITE_DIR:-}/vtune-lite" "$HOME/vtune-lite/build/vtune-lite" /opt/*/profiling_tools/bin/vtune-lite /usr/local/bin/vtune-lite; do
    if [ -x "$p" ]; then VTL="$p"; break; fi
  done
fi
if [ -n "$VTUNE" ]; then
  line OK vtune "$(readlink -f "$VTUNE" 2>/dev/null) (after sourcing $SETVARS)"
  # The adapters VTune would target by default (help text only, no collection).
  TGLIST=$(bash -c 'source "$1" --force >/dev/null 2>&1 < /dev/null; timeout 60 vtune -help collect gpu-hotspots 2>/dev/null' _ "$SETVARS" \
    | awk '/^target-gpu/ {f=1} f && /Default value:/ {print $3; exit}')
  if [ -n "$TGLIST" ]; then
    case ",$TGLIST," in
      *",$TARGET_GPU,"*) line INFO vtune_target_gpus "VTune default target-gpu=$TGLIST; the profiled dGPU is $TARGET_GPU" ;;
      *) line WARN vtune_target_gpus "VTune default target-gpu=$TGLIST does not list $TARGET_GPU (derived from PCI $DGPU_BDF): pick the right entry by hand" "" ;;
    esac
  fi
else
  line MISSING vtune "not found on PATH after sourcing $SETVARS" \
    "install Intel VTune Profiler in the oneAPI tree the build sources (or use vtune-lite, below)"
fi
if [ -n "$OCLOC" ]; then line OK ocloc "$OCLOC (asm: ocloc disasm of the kernel zebin)"
else line MISSING ocloc "not found after sourcing $SETVARS (no asm)" "install the Intel GPU compute runtime / ocloc package (intel-ocloc) or the oneAPI compiler"; fi
if [ -n "$VTL" ]; then
  line OK vtune_lite "$VTL"
else
  line MISSING vtune_lite "no vtune-lite (or unitrace) binary found (alternative when VTune counters fail)" \
    "build it (no sudo; an agent can do this): git clone https://github.com/intel/vtune-lite && source $SETVARS && cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_WITH_MPI=0 -S vtune-lite/src -B vtune-lite/build && cmake --build vtune-lite/build -j4"
fi

# ---- metrics libraries (VTune AND vtune-lite counters) ------------------------------
# VTune's HW metrics load libigdmd.so (intel-metrics-discovery) at collection time;
# without it (or with an unresolved dependency such as libdrm.so.2) the collection
# fails with "neither libigdmd.so nor libmd.so was found". Check it really loads.
findlib() {  # findlib <soname-prefix> -> first path
  p=$(ldconfig -p 2>/dev/null | awk -v n="$1" '$1 ~ "^"n {print $NF; exit}')
  if [ -z "$p" ]; then
    for d in /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib /usr/local/lib /opt/intel/oneapi/vtune/latest/lib64; do
      for f in "$d/$1"*; do [ -e "$f" ] && { p="$f"; break 2; }; done
    done
  fi
  printf '%s' "$p"
}
METRICS_OK=1
MDLIB=$(findlib libigdmd.so)
[ -n "$MDLIB" ] || MDLIB=$(findlib libmd.so)
if [ -z "$MDLIB" ]; then
  METRICS_OK=0
  line MISSING libigdmd "no libigdmd.so (intel-metrics-discovery): VTune and vtune-lite HW counters fail (\"neither libigdmd.so nor libmd.so was found\")" \
    "sudo apt-get install ./intel-metrics-discovery*.deb   (in the container image too; .deb from the kobuk-team/intel-graphics PPA, not in the Ubuntu archive)"
else
  unres=$(ldd "$MDLIB" 2>/dev/null | awk '/not found/ {print $1}' | tr '\n' ' ')
  if [ -n "$unres" ]; then
    METRICS_OK=0
    line MISSING libigdmd "$MDLIB is present but does not load: unresolved $unres" \
      "install the packages that provide: $unres (libdrm.so.2 -> sudo apt-get install libdrm2)"
  else
    line OK libigdmd "$MDLIB loads (ldd: no unresolved dependency)"
  fi
fi
DRM=$(findlib libdrm.so.2)
if [ -n "$DRM" ]; then line OK libdrm "$DRM"
else METRICS_OK=0; line MISSING libdrm "libdrm.so.2 not found (needed by the metrics library)" "sudo apt-get install libdrm2   (in the container image too)"; fi
MLLIB=$(findlib libigdml.so)
VTL_METRICS_OK=$METRICS_OK
if [ -n "$MLLIB" ]; then line OK intel-metrics-library "$MLLIB (vtune-lite counters)"
else VTL_METRICS_OK=0; line WARN intel-metrics-library "libigdml.so not found: vtune-lite -q / --stall-sampling find no metrics (VTune does not need it)" \
  "sudo apt-get install ./intel-metrics-library*.deb   (kobuk-team/intel-graphics PPA)"; fi

# ---- EuStallSampling (vtune-lite stall sampling) ------------------------------------
EUSTALL=unknown
if [ -n "$VTL" ] && [ "$PROBE_GPU" = 1 ]; then
  if [ "$VTL_METRICS_OK" = 1 ]; then
    out=$(timeout -s KILL 30 "$VTL" --metric-list 2>&1 < /dev/null)
    if printf '%s' "$out" | grep -q EuStallSampling; then EUSTALL=yes; line OK eu_stall_sampling "vtune-lite --metric-list lists EuStallSampling"
    else EUSTALL=no; line MISSING eu_stall_sampling "vtune-lite --metric-list does not list EuStallSampling" \
      "sudo sysctl -w dev.xe.observation_paranoid=0 and run privileged in a container; re-check the metrics packages"; fi
  else
    EUSTALL=no; line WARN eu_stall_sampling "not probed: the metrics packages are missing (vtune-lite would abort and leave a deadlocked child)" ""
  fi
elif [ -n "$VTL" ]; then
  line INFO eu_stall_sampling "not probed (--no-gpu)"
fi

# ---- clock lock (timing noise, P1-1) -------------------------------------------------
for n in $CARDS; do
  b=/sys/class/drm/card$n
  mn=""; mx=""
  if [ -r "$b/device/tile0/gt0/freq0/min_freq" ]; then mn=$(readf "$b/device/tile0/gt0/freq0/min_freq"); mx=$(readf "$b/device/tile0/gt0/freq0/max_freq")
  elif [ -r "$b/gt_min_freq_mhz" ]; then mn=$(readf "$b/gt_min_freq_mhz"); mx=$(readf "$b/gt_max_freq_mhz"); fi
  [ -n "$mn" ] || continue
  if [ "$mn" = "$mx" ]; then line OK "clock_card$n" "locked at $mn MHz"
  else line WARN "clock_card$n" "not locked (min $mn, max $mx MHz): the run's verify uses the interleaved A/B noise gate" \
    "sudo bash tools/lock_freq.sh <mhz> $n --save <state.json>   (director_agent does this when root is available)"; fi
done

# ---- one real tiny collection (opt-in; writes only under --result-dir) --------------
COLLECT_FULL=unknown; COLLECT_STALL=unknown
if [ -n "$COLLECT_EXE" ]; then
  if [ -z "$VTUNE" ]; then
    line WARN vtune_collection "not run: no VTune" ""
  elif [ ! -x "$COLLECT_EXE" ]; then
    line WARN vtune_collection "not run: $COLLECT_EXE is not an executable" ""
  else
    mkdir -p "$RESULT_DIR"
    res=$(bash -c '
      source "$1" --force >/dev/null 2>&1 < /dev/null
      [ -n "$4" ] && export ZE_AFFINITY_MASK="$4"
      export TMPDIR="$2" TEMP="$2" TMP="$2"
      cd "$2" || exit 9
      TG=(); [ -n "$5" ] && TG=(-knob "target-gpu=$5")
      timeout -s KILL 240 vtune -collect gpu-hotspots -knob characterization-mode=overview "${TG[@]}" \
        -result-dir "$2/pf_compute" -- "$3" > "$2/pf_compute.log" 2>&1
      echo "compute_rc=$?"
      vtune -report hotspots -group-by=computing-task -format csv -result-dir "$2/pf_compute" > "$2/pf_compute.csv" 2>>"$2/pf_compute.log"
      timeout -s KILL 240 vtune -collect gpu-hotspots -knob profiling-mode=source-analysis -knob source-analysis=stall-sampling "${TG[@]}" \
        -result-dir "$2/pf_stall" -- "$3" > "$2/pf_stall.log" 2>&1
      echo "stall_rc=$?"
    ' _ "$SETVARS" "$RESULT_DIR" "$(readlink -f "$COLLECT_EXE")" "$ZE_MASK" "$([ "$NGPU" -gt 1 ] && printf '%s' "$TARGET_GPU")" 2>&1)
    crc=$(printf '%s\n' "$res" | sed -n 's/^compute_rc=//p'); src=$(printf '%s\n' "$res" | sed -n 's/^stall_rc=//p')
    # XVE / EU-array columns with a number in a non-header row = counters arrived.
    if [ "$crc" = 0 ] && head -1 "$RESULT_DIR/pf_compute.csv" 2>/dev/null | grep -qiE 'XVE|EU Array' \
       && awk -F'\t|,' 'NR>1 && $0 ~ /[0-9]/ {n++} END {exit !(n>0)}' "$RESULT_DIR/pf_compute.csv" 2>/dev/null; then
      COLLECT_FULL=yes; line OK vtune_gpu_collection "overview collect rc=0 with XVE columns ($RESULT_DIR/pf_compute.csv)"
    else
      COLLECT_FULL=no
      err=$(grep -m1 -iE 'error|cannot|neither|not found' "$RESULT_DIR/pf_compute.log" 2>/dev/null)
      line MISSING vtune_gpu_collection "overview collect rc=${crc:-?}, no XVE columns: ${err:-see $RESULT_DIR/pf_compute.log}" \
        "fix the MISSING items above (observation_paranoid, libigdmd/libdrm in the container, target-gpu with an iGPU present, then container privilege), then re-run with --collect"
    fi
    if [ "$src" = 0 ]; then COLLECT_STALL=yes; line OK vtune_stall_sampling "stall-sampling collect rc=0 ($RESULT_DIR/pf_stall)"
    else COLLECT_STALL=no; line MISSING vtune_stall_sampling "stall-sampling collect rc=${src:-?}: $(grep -m1 -iE 'error|cannot' "$RESULT_DIR/pf_stall.log" 2>/dev/null)" \
      "if the error names ptrace: sudo sysctl -w kernel.yama.ptrace_scope=0"; fi
  fi
fi

# ---- expected level (inference; director_agent's probe is the measurement) ----------
PRIV_OK=1
if [ "$IN_CONTAINER" = 1 ] && [ "$CAP_OK" = 0 ] && [ "$PRIVILEGED" = 0 ]; then PRIV_OK=0; fi
# stall_asm = stall sampling and/or asm without counters; full = counters too.
LEVEL=none
if [ -n "$OCLOC" ] || [ -n "$VTUNE" ] || [ "$EUSTALL" = yes ]; then LEVEL=stall_asm; fi
if [ "$OBS_OK" = 1 ] && [ "$PRIV_OK" = 1 ] && [ "$METRICS_OK" = 1 ]; then
  if [ -n "$VTUNE" ] || { [ -n "$VTL" ] && [ "$VTL_METRICS_OK" = 1 ]; }; then LEVEL=full; fi
fi
# A real collection overrides the inference.
if [ "$COLLECT_FULL" = yes ]; then LEVEL=full
elif [ "$COLLECT_FULL" = no ] && [ "$LEVEL" = full ]; then LEVEL=stall_asm; fi
if [ "$COLLECT_STALL" = no ] && [ "$COLLECT_FULL" != yes ] && [ -z "$OCLOC" ]; then LEVEL=none; fi
if [ "$COLLECT_FULL" != unknown ]; then how="from the items above and the --collect run"; else how="inferred from the items above; to be verified by a real collection (--collect or director_agent's probe)"; fi
echo "PREFLIGHT_EXPECTED_LEVEL=$LEVEL   ($how)"
echo "PREFLIGHT_MISSING=$MISSING"
exit 0
