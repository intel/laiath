# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Test tiers: smoke = `-m "not heavy"`, full = everything.

`heavy` is added here to modules (and single tests) that start Chrome, node, an
HTTP server or a subprocess, directly or through the code under test. While a run
selects `not heavy`, an autouse guard makes any such start from an unmarked test
fail: it raises, and it also fails the item at teardown, so a test that swallows
the error still fails.
"""
import os
import socketserver
import subprocess

import pytest

# launch.py would bind or refuse by the active tasks of the real checkout; tests of other behavior opt out
os.environ.setdefault('LAIATH_MONITOR_TASK_BIND', 'off')

HEAVY_MODULES = {
    'test_harness_monitor_caps', 'test_harness_monitor_graph', 'test_harness_monitor_origin',
    'test_harness_monitor_sim', 'test_harness_monitor_vpies', 'test_harness_monitor_binding',
    'test_harness_monitor_j60_v01',
    'test_harness_monitor_newest', 'test_harness_monitor_final_page', 'test_harness_monitor_scopepage',
    'test_harness_monitor_server', 'test_launch', 'test_harness_monitor_episode',
    'test_harness_monitor_drift', 'test_harness_monitor_fixgaps',
    # code under test spawns (git / node via collect, hra_lib, flow_state, main_work, ...)
    'test_harness_monitor_graphhist', 'test_harness_monitor_local',
    'test_harness_monitor_panes', 'test_harness_monitor_scopechg',
    # problems-skills task: node page model, wired collector, graph owner
    'test_harness_monitor_problemspage', 'test_harness_monitor_skillswire',
    'test_harness_monitor_ctxcard', 'test_harness_monitor_graphown',
    # compactions task: header cards / folds page model, skills-by-stage page model (node stub DOM)
    'test_harness_monitor_cardsfolds', 'test_harness_monitor_skstpage',
    # machine gauge panel: node page model + server.py --once per test
    'test_harness_monitor_gauges',
    # auto-compact window sources: server.py --once + render_static.py + node per test
    'test_harness_monitor_compactsrc',
    # local-llm panel: node page model, collector + git + local servers, Chrome screenshots
    'test_harness_monitor_llmpage', 'test_harness_monitor_llmsection', 'test_harness_monitor_llmshots',
    # headless combined-session flow: server.py --once per test; Chrome screenshots with layout checks
    'test_harness_monitor_mergeflow', 'test_harness_monitor_epicshots',
    # every test spawns: server.py --once / node page model per test
    'test_harness_monitor_hdrcards', 'test_harness_monitor_staleskew',
}
# modules that mix light and heavy tests: only the named tests are heavy
HEAVY_TESTS = {
    # node page model + build_snapshot fixture home per test
    'test_harness_monitor_machinefacts': {'test_machine_facts_rows_rendered', 'test_machine_facts_page_not_present',
                                          'test_machine_facts_new_facts_rendered', 'test_machine_facts_partly_unknown_reason',
                                          # call _node() (node subprocess)
                                          'test_machine_facts_partly_one_line_per_field_no_repeat',
                                          'test_machine_facts_unknown_composite_one_line_per_field',
                                          'test_machine_facts_value_one_line_per_top_level_part',
                                          'test_machine_facts_not_applicable_badge', 'test_machine_facts_byte_sizes_in_mib'},
    'test_harness_monitor_page': {'test_render_fixture_layout_and_running_rows', 'test_poll_delay_from_refresh_s_behaviour',
                                         'test_cost_estimate_labels',
                                         'test_epic_link_columns', 'test_epic_rollup_rows',
                                         'test_epic_strings_textcontent_only', 'test_page_without_epic_element',
                                         'test_epic_verdict_cells', 'test_epic_verdict_class_and_plural',
                                         'test_epic_source_line', 'test_epic_merged_highlight_classes',
                                         'test_epic_merged_detail_rows_textcontent', 'test_epic_mode_current_row_class',
                                         # node page model (HG-002)
                                         'test_epic_bar_bad_shape_no_throw', 'test_epic_bar_hidden_in_static_snapshot',
                                         'test_epic_bar_live_renders_chips', 'test_epic_bar_rerender_and_transition',
                                         'test_epic_feature_column'},
    # node page model per test (HG-002)
    'test_harness_monitor_perfpage': {'test_perf_live_busy_rounded_and_empty_table_note', 'test_perf_page_fixture',
                                      'test_perf_page_no_profile', 'test_perf_page_temp', 'test_perf_page_trust'},
    'test_harness_monitor_perfledger': {'test_chain_same_as', 'test_inprogress_inflight', 'test_page_inprogress',
                                        'test_page_ko_finished_and_absent', 'test_page_ko_guard_colour_and_not_measured',
                                        'test_page_ko_head_running_time', 'test_page_ko_kernels_guard',
                                        'test_page_ko_loop_box_labels_and_progress',
                                        'test_page_ko_no_result_attempt_counts_finished',
                                        'test_page_ko_polish_budget_guard_unmeasured',
                                        'test_page_ko_progress_early_end_and_missing', 'test_page_ko_running',
                                        'test_page_ko_title_kernel_chip_and_max_width', 'test_page_now_chain_zero_cells',
                                        'test_page_now_panel', 'test_page_progress',
                                        'test_page_renders_ab_mark_edge_within_and_side_column',
                                        'test_page_renders_why_block_and_free_text_fallback',
                                        'test_page_shows_whole_accepted_reason_one_part_per_line'},
    'test_harness_monitor_perfloop': {'test_parity_all_scenarios', 'test_parity_counts_and_source'},
    # render_static.py + chrome-headless-shot shot.py subprocess per test
    'test_harness_monitor_perfshots': {'test_perfshots_e2e', 'test_perfshots_controls', 'test_perfshots_trust'},
    'test_harness_monitor_perfwfshots': {'test_wfshots_e2e', 'test_wfshots_control'},
    # render_static.py + node per test
    'test_harness_monitor_position': {'test_page_marks_last_step', 'test_flow_labels_one_font_size_boxes_fit',
                                      'test_debug_to_promote_bypass_arc'},
    # build_snapshot fixture home / server --once per test
    'test_harness_monitor_problemorder': {'test_refresh_order_stable_and_state_change_moves_top'},
    # `-c` wrapper subprocess running server --once
    'test_harness_monitor_debugloop': {'test_return_three_loops_in_sequence'},
    'test_harness_monitor_loopdraw': {'test_loop_edges_clear_boxes', 'test_return_bus_crosses_nothing', 'test_replan_return_route',
                                      'test_crossing_budget', 'test_live_entry_bypass_no_overlap', 'test_lit_edge_drawn_over_idle',
                                      'test_dom_phase_loop_render'},
    'test_harness_monitor_uncommitted': {'test_run_by_rendered'},
    # server.py --once subprocess copy and/or render_static.py + node per test
    'test_harness_monitor_edges': {'test_s4_single_active_edge', 'test_s7_no_active_edge', 'test_parallel_entry_falls_back_to_largest_start',
                                   'test_fix26_headless_not_mine_edge_and_replan_detectors',
                                   'test_fix44_debug_fail_re_only_suppressed_by_next_line_testset_wrong',
                                   'test_fix26_revision_of_written_plan_is_replan', 'test_not_mine_legend_note'},
    'test_harness_monitor_external': {'test_pool_frame_and_captions', 'test_entry_paths_clear_every_other_box_for_every_stage_target',
                                      'test_entry_label_forms', 'test_badge_only_where_hands_on_and_title_lists_items',
                                      'test_badge_title_caps_at_ten_lines', 'test_panel_iff_items_click_toggles_and_survives_rerender',
                                      'test_legend_titles_and_status_notes',
                                      'test_old_shape_snapshot_and_missing_main_render_without_entry_or_talk',
                                      'test_entry_gutter_follows_leftmost_main_row_box', 'test_entry_lighting_table',
                                      'test_entry_css_and_legend', 'test_badge_identical_for_active_and_dim_entry',
                                      'test_pre_5c_entry_without_into_current_falls_back_to_current',
                                      'test_during_column_summary_and_main_hint', 'test_main_box_with_hint_geometry'},
    'test_harness_monitor_smokecommit': {'test_stage_needs_committed_pass', 'test_uncommitted_rendered'},
    'test_harness_monitor_unobserved': {'test_no_task_bound_is_unchanged', 'test_page_draws_unobserved'},
    'test_harness_monitor_xgroup': {'test_cross_row_bypass_arc_clears_boxes_and_idle_edges_visible',
                                    'test_user_reported_debug_draws_no_bypass_arc', 'test_parallel_running_steps_are_separate_positions',
                                    'test_edge_labels_do_not_overlap_labels_or_boxes'},
    # server.py --once (gauges._serve) / node page model / watcher process / git child per test
    'test_harness_monitor_gpumem': {'test_gpu_mem_from_collector', 'test_gpu_mem_donut_pct_and_gib', 'test_gauge_row_donuts_aligned',
                                    'test_gpu_mem_title_pool_by_class', 'test_gpu_mem_unknown_reasons',
                                    'test_gpu_mem_no_software_donut', 'test_gpu_mem_stale_wins'},
    'test_harness_monitor_local_watch': {'test_watcher_from_consoleless_parent_opens_no_terminal'},
    'test_harness_monitor_partialpass': {'test_pie_counts_partial_row'},
    'test_harness_monitor_precheck': {'test_precheck_page_section', 'test_precheck_shot'},
    'test_harness_monitor_precedents': {'test_precedents_page_section', 'test_precedents_shot'},
    'test_harness_monitor_runtable': {'test_clean_tree_run_is_committed_only', 'test_fix_verify_run_on_edited_scope_is_uncommitted_only',
                                      'test_later_fix_verify_with_pending_record_is_uncommitted'},
}

MSG = 'smoke test must be marked heavy'


def pytest_configure(config):
    config.addinivalue_line('markers', 'heavy: starts Chrome, node, an HTTP server or a subprocess (full tier only)')


def pytest_collection_modifyitems(config, items):
    for item in items:
        mod = item.module.__name__.rsplit('.', 1)[-1]
        if mod in HEAVY_MODULES or item.originalname in HEAVY_TESTS.get(mod, ()) or item.name in HEAVY_TESTS.get(mod, ()):
            item.add_marker(pytest.mark.heavy)


def _smoke_selected(config):
    return 'not heavy' in (config.getoption('-m', default='') or '')


@pytest.fixture(autouse=True)
def _smoke_flow_no_git(request, monkeypatch):
    """Smoke only: flow_verify.direction() runs `git` whenever the checkout's flow files differ from flow.json (drift),
    so every unmarked build_snapshot test would spawn on a drifted checkout. Make `subprocess.run(['git', ...])` fail
    like a missing repo (rc 128 -> ('undecided', 'no-git'), a defined path) so the smoke tier does not depend on the
    checkout's drift state. Patched on the subprocess module because several tests re-import the source modules fresh.
    Other spawns stay denied by _smoke_guard."""
    if not _smoke_selected(request.config) or request.node.get_closest_marker('heavy'):
        yield
        return
    real_run = subprocess.run

    def run(cmd, *a, **k):
        if isinstance(cmd, (list, tuple)) and cmd and str(cmd[0]) == 'git':
            return subprocess.CompletedProcess(cmd, 128, '', 'smoke tier: git not run')
        return real_run(cmd, *a, **k)

    monkeypatch.setattr(subprocess, 'run', run)
    yield


@pytest.fixture(autouse=True)
def _smoke_guard(request, monkeypatch):
    if not _smoke_selected(request.config) or request.node.get_closest_marker('heavy'):
        yield
        return
    violations = []

    def deny(what):
        violations.append(what)
        raise RuntimeError(MSG)

    orig_popen = subprocess.Popen.__init__
    orig_bind = socketserver.TCPServer.server_bind

    def popen(self, *a, **k):
        deny('subprocess.Popen')

    def bind(self, *a, **k):
        deny('TCPServer.server_bind')

    monkeypatch.setattr(subprocess.Popen, '__init__', popen)
    monkeypatch.setattr(socketserver.TCPServer, 'server_bind', bind)
    yield
    monkeypatch.setattr(subprocess.Popen, '__init__', orig_popen)
    monkeypatch.setattr(socketserver.TCPServer, 'server_bind', orig_bind)
    if violations:
        pytest.fail('%s: %s' % (MSG, ', '.join(violations)), pytrace=False)

# Route every default temp call (pytest basetemp, tempfile) under `<checkout>/.laiath/tmp/run/` (rule: .claude/rules/environment-and-shell.md).
import importlib.util as _ilu
from pathlib import Path as _Path

# Nearest ancestor holding the script: test_harness_monitor_docs.py copies this file under `.laiath/tmp/run/...`, where
# a fixed parents[4] points inside the scratch dir.
_lt_path = next((p / '.laiath' / 'scripts' / 'laiath_tmp.py' for p in _Path(__file__).resolve().parents
                 if (p / '.laiath' / 'scripts' / 'laiath_tmp.py').is_file()),
                _Path(__file__).resolve().parents[4] / '.laiath' / 'scripts' / 'laiath_tmp.py')
_spec = _ilu.spec_from_file_location('laiath_tmp', _lt_path)
_lt = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_lt)
_lt.use_for_process()
