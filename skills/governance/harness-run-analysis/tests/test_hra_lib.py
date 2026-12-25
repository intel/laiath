# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
sys.path.insert(0, str(HERE))

import fixture_dump as fx  # noqa: E402
import hra_lib  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.addCleanup(self._td.cleanup)

    def load(self, **kw):
        dump = fx.build(self.root, **kw)
        lay = hra_lib.find_layout(dump)
        return lay, hra_lib.load_run(lay)


class LayoutTests(Base):
    def test_layout_both_variants(self):
        for variant, rel in (('artifacts', 'artifacts/artifacts'), ('archive', 'archive/archive/artifacts')):
            with self.subTest(variant):
                dump = fx.build(self.root / variant, layout=variant)
                lay = hra_lib.find_layout(dump)
                self.assertEqual(lay['artifacts'], dump / rel)
                self.assertEqual(lay['console'].name, fx.CONSOLE_NAME)
                self.assertEqual(lay['main_jsonl'].name, 'resolve_session.jsonl')
                self.assertEqual(lay['task_dir'].name, fx.TASK)
                self.assertEqual(lay['subagent_dir'].name, 'subagents')
                self.assertEqual(lay['events'].name, 'events.ndjson')
                for k in ('subtasks', 'pr_result', 'resolve_diff', 'resolve_meta'):
                    self.assertTrue(lay[k].exists(), k)

    def test_extract_tar_no_overwrite(self):
        dump = fx.build(self.root, tarred=True)
        work = self.root / 'work'
        work.mkdir()
        sentinel = work / f'{fx.SID}.jsonl'
        sentinel.write_text('SENTINEL')
        lay = hra_lib.find_layout(dump, work=work)
        self.assertEqual(sentinel.read_text(), 'SENTINEL')
        self.assertTrue(str(lay['subagent_dir']).startswith(str(work)))
        self.assertTrue(str(lay['events']).startswith(str(work)))
        self.assertEqual(len(list(lay['subagent_dir'].glob('agent-*.jsonl'))), 4)
        self.assertFalse((dump / 'x').exists())
        no = hra_lib.find_layout(fx.build(self.root / 'n', tarred=True), extract=False)
        self.assertIsNone(no['subagent_dir'])
        self.assertIsNone(no['events'])

    def test_extract_removes_stale_partial_sibling(self):
        dump = fx.build(self.root, tarred=True)
        work = self.root / 'work'
        stale = self.root / 'work.partial-x' / 'subagents'
        stale.mkdir(parents=True)
        (stale / 'agent-z.jsonl').write_text('{}')
        lay = hra_lib.find_layout(dump, work=work)
        self.assertFalse((self.root / 'work.partial-x').exists())
        self.assertTrue(str(lay['subagent_dir']).startswith(str(work)))

    def test_extract_killed_midway_leaves_no_partial_file(self):
        import tarfile
        from unittest import mock
        dump = fx.build(self.root, tarred=True)
        work = self.root / 'work'
        real = tarfile.TarFile.extractall

        def boom(self_, path='.', members=None, **kw):
            real(self_, path, members=[next(iter(self_))], **kw)
            raise OSError('killed')
        with mock.patch.object(tarfile.TarFile, 'extractall', boom):
            with self.assertRaises(OSError):
                hra_lib.find_layout(dump, work=work)
        self.assertEqual([p for p in work.rglob('*') if p.is_file()], [])
        self.assertEqual(list(self.root.glob('work.partial-*')), [])
        lay = hra_lib.find_layout(dump, work=work)
        self.assertEqual(len(list(lay['subagent_dir'].glob('agent-*.jsonl'))), 4)

    def test_missing_optional_is_none(self):
        lay = hra_lib.find_layout(self.root)
        self.assertIsNone(lay['artifacts'])
        self.assertIsNone(lay['events'])


class RunTests(Base):
    def test_attribution(self):
        _, run = self.load()
        self.assertEqual(len(run.agents), 5)
        self.assertEqual(run.agents[fx.AIDS['debug']].type, 'debug')
        self.assertEqual(run.agents[fx.AIDS['debug']].subtask, 't2')
        self.assertEqual(run.unattributed, fx.UNATTRIBUTED)
        bt = {k: round(v, 2) for k, v, _ in hra_lib.cost_by(run, 'type')}
        self.assertEqual(bt, fx.COST_BY_TYPE)
        self.assertAlmostEqual(sum(r.cost for r in run.reqs), fx.TOTAL_USD)
        self.assertEqual(len([r for r in run.reqs if r.agent is None]), 1)
        self.assertIn('compaction/other', [k for k, _, _ in hra_lib.cost_by(run, 'agent')])
        self.assertEqual(sum(n for _, _, n in hra_lib.cost_by(run, 'model')), 8)

    def test_main_idle(self):
        _, run = self.load()
        idle = hra_lib.main_idle(run)
        self.assertEqual(idle['events'], fx.IDLE['events'])
        self.assertAlmostEqual(idle['usd'], fx.IDLE['usd'])
        self.assertEqual(idle['cc_tokens'], fx.IDLE['cc_tokens'])
        self.assertAlmostEqual(idle['list'][0][0], fx.IDLE['at_min'])
        self.assertEqual(hra_lib.main_idle(run, ttl_s=2000)['events'], 0)

    def test_phases(self):
        _, run = self.load()
        auto = {p['name']: round(p['usd'], 2) for p in hra_lib.phases(run)}
        self.assertEqual(auto, fx.PHASES_AUTO)
        self.assertEqual(hra_lib.phases(run)[0]['split'], {'main': 1.5, 'plan': 2.0})
        spec = {p['name']: round(p['usd'], 2) for p in hra_lib.phases(run, fx.PHASES_SPEC_STR)}
        self.assertEqual(spec, fx.PHASES_SPEC)

    def test_ledger_groups(self):
        lay, run = self.load()
        g = {x['item']: x for x in hra_lib.ledger_groups(run, hra_lib._json(lay['subtasks']))}
        self.assertEqual(set(g), {'design L1', 'implement WP1', 'debug loop'})
        self.assertAlmostEqual(g['design L1']['usd'], 2.0)
        self.assertAlmostEqual(g['implement WP1']['usd'], 1.5)
        self.assertEqual((g['implement WP1']['est'], g['implement WP1']['act']), (20, 25))
        d = g['debug loop']
        self.assertAlmostEqual(d['usd'], 3.25)
        self.assertEqual(d['calls'], 5)
        self.assertAlmostEqual(d['agent_min'], 100 / 60 + 70 / 60)
        self.assertAlmostEqual(d['span_min'], 200 / 60)
        self.assertEqual(sorted(d['tids']), ['t2', 't3'])

    def test_agent_profiles(self):
        lay, run = self.load()
        prof = {p['type']: p for p in hra_lib.agent_profiles(run, hra_lib._json(lay['subtasks']))}
        i = prof['implement']
        self.assertEqual((i['calls'], i['first_edit_idx'], i['reads'], i['dup_reads']), (3, 3, 2, 1))
        self.assertEqual(i['top_reread'], [('f.rs', 2)])
        self.assertEqual((i['est'], i['act']), (20, 25))
        self.assertIsNone(prof['plan']['est'])
        self.assertEqual(prof['plan']['first_edit_idx'], 3)
        d = prof['debug']
        self.assertIsNone(d['first_edit_idx'])
        self.assertEqual(d['bash_cats'], {'explore': 1, 'test': 1, 'build': 1, 'val': 0, 'git': 1, 'other': 0})
        self.assertEqual((d['build_fails'], d['errors']), (1, 1))
        self.assertAlmostEqual(d['peakK'], 3.5)
        self.assertEqual(prof['runner']['bash_cats']['val'], 1)

    def test_validation_summary(self):
        lay, run = self.load()
        v = hra_lib.validation_summary(lay['task_dir'], run.t0)
        self.assertEqual(v['outcomes'], {'PASS': 3, 'FAIL': 1, 'INCONCLUSIVE': 1})
        self.assertEqual(v['per_commit']['aaaaaaaa'], {'PASS': 1, 'FAIL': 1, 'INCONCLUSIVE': 1})
        self.assertEqual([r['case'] for r in v['non_pass']], ['V02', 'V03'])
        self.assertEqual([r['case'] for r in v['forced']], ['V04'])
        self.assertEqual(v['at_base'], 1)
        self.assertEqual((v['gpu_s'], v['local_s']), (150, 35))
        self.assertAlmostEqual(v['first_record_min'], 1.0)
        self.assertAlmostEqual(v['first_status_case_min'], 2.0)
        self.assertFalse([r for r in v['non_pass'] if r['case'] == 'V03'][0]['has_tree'])
        self.assertFalse(v['status']['summary']['gate_ready'])
        self.assertEqual(hra_lib.validation_summary(None, run.t0)['outcomes'], {})

    def test_deny_summary(self):
        _, run = self.load()
        d = hra_lib.deny_summary(run)
        by = {(x['type'], x['gate']): x['n'] for x in d['by']}
        self.assertEqual(by, {('debug', 'exit'): 1, ('runner', 'TESTS GATE'): 1})
        self.assertEqual(d['n_gate'], 1)
        self.assertEqual(len(d['rows']), 2)
        self.assertEqual(len(d['tool_decision_rejects']), 1)
        r = d['tool_decision_rejects'][0]
        self.assertEqual((r['tool'], r['source'], r['type']), ('Agent', 'hook', 'main'))

    def test_debug_rounds(self):
        _, run = self.load()
        rows = hra_lib.debug_rounds(run)
        dbg = [r for r in rows if r['kind'] == 'debug']
        self.assertEqual(len(dbg), 1)
        r = dbg[0]
        self.assertEqual((r['tid'], r['calls'], r['class']), ('t2', 4, ''))
        self.assertAlmostEqual(r['usd'], 3.0)
        self.assertAlmostEqual(r['min'], 100 / 60)
        self.assertAlmostEqual(r['next_runner']['usd'], 0.25)
        self.assertAlmostEqual(r['next_runner']['min'], 70 / 60)
        ex = [x for x in rows if x['kind'] == 'experiment']
        self.assertEqual([(x['id'], x['status'], x['raw_data_path']) for x in ex], [('e1', 'done', 'raw/e1.txt')])

    def test_debug_rounds_numbered_graphs(self):
        import json
        import os
        lay, run = self.load()
        g2 = Path(run.task_dir) / 'debug-graph-2.json'
        g2.write_text(json.dumps(dict(experiments=[dict(id='e2', command='c', status='done')])), encoding='utf-8')
        os.utime(g2, (4e9, 4e9))
        ex = [x for x in hra_lib.debug_rounds(run) if x['kind'] == 'experiment']
        self.assertEqual([(x['id'], x['graph']) for x in ex], [('e1', 'debug-graph.json'), ('e2', 'debug-graph-2.json')])

    def test_run_metrics(self):
        lay, run = self.load()
        m = hra_lib.run_metrics(lay, run)
        exp = {'rc': 0, 'cap': 'False ($50)', 'base_sha': '0c8dbbd0a', 'source': 'github#1', 'gate_ready': False,
               'cases': 5, 'tier0_pass': '1/2', 'all_pass': '3/5', 'gpu_pass': '1/3', 'check_ran': 0,
               'cost': 13.0, 'cost_meta': 11.4, 'unattributed': 1, 'wall_min': 20, '$main': 5.5, '$plan': 2.0,
               '$implement': 1.5, '$debug': 3.0, '$runner': 0.25, '$compaction/other': 0.75, 'n_agents': 4,
               'impl_est_vs_act': '20/25 (1.25x, 0/1 >2x)', 'impl_agents': 1, 'compactions': 1,
               'compact_by': {'main': 1}, 'main_peak_ctxK': 35, 'plan_spawns': 1, 'first_val_run_min': 1,
               'val_records': 5, 'FAIL/INC': '1/1', 'infra_classified': 1, 'denies': 1,
               'denies_by': {'main:Agent': 1}, 'main_idle_rewrites': '1 events $4.00', '$per_pass_case': 4.33,
               'research_agents': 0}
        for k, v in exp.items():
            self.assertEqual(m.get(k), v, k)
        self.assertTrue(m['plan_L1'].startswith('2 calls before 1st write / 3 total, $2.00'))
        self.assertTrue(m['max_calls'].startswith('debug 4'))

    def test_run_metrics_tier0_legacy(self):
        lay, run = self.load()
        m = hra_lib.run_metrics(lay, run)
        self.assertEqual((m['tier0_pass'], m['all_pass']), ('1/2', '3/5'))

    def test_run_metrics_tier0_new(self):
        lay, run = self.load()
        case = lambda i, st, oc, tier: dict(id=i, state=st, last_outcome=oc, tier=tier, machine_required='local')
        cases = [case('V01', 'fresh', 'PASS', 'tier0'), case('V02', 'fresh', 'FAIL', 'tier0'),
                 case('V03', 'stale', 'INCONCLUSIVE', 'tier0'), case('V04', 'fresh', 'PASS', 'tier1'),
                 case('V05', 'fresh', 'PASS', 'tier2'), case('V06', 'fresh', 'FAIL', 'tier2')]
        (Path(lay['task_dir']) / 'validation-status.json').write_text(json.dumps(dict(
            schema='validation-status/v1', taxonomy={'g': {'s': cases}}, summary=dict(gate_ready=False))),
            encoding='utf-8')
        m = hra_lib.run_metrics(lay, run)
        self.assertEqual((m['tier0_pass'], m['all_pass']), ('1/3', '3/6'))


FIXTURE = HERE.parents[1] / 'harness-monitor' / 'tests' / 'fixtures' / 'scope_tokens' / 'usage.json'


def _fixture_run(extra_plan_after_impl=False):
    fj = json.loads(FIXTURE.read_text(encoding='utf-8'))
    agents, reqs = {}, []

    def usage(ag, aid, t, rows):
        for i, u in enumerate(rows):
            mid = f'{aid}{i}'
            ag.usage[mid] = (t + i, 'm', u['in'], u['out'], u['cr'], u['cc'], 0)
            reqs.append(hra_lib.Req(t=t + i, pid='p', cost=1.0, inp=u['in'], out=u['out'], cr=u['cr'], cc=u['cc'],
                                    model='m', dur_ms=1, qs='x', agent=aid, mid=mid))

    for a in fj['agents']:
        t = 1000.0 + a['t_offset']
        agents[a['aid']] = hra_lib.Agent(aid=a['aid'], type=a['type'], t0=t, t1=t + a.get('dur', 30))
        usage(agents[a['aid']], a['aid'], t, a['usage'])
    main = agents['MAIN'] = hra_lib.Agent(aid='MAIN', type='main', t0=1000.0, t1=1500.0)
    for i, u in enumerate(fj['main']['usage']):
        main.usage[f'MAIN{i}'] = (1000.0 + i, 'm', u['in'], u['out'], u['cr'], u['cc'], 0)
    u = fj['unattributed_request']
    reqs.append(hra_lib.Req(t=1450.0, pid='p', cost=1.0, inp=u['in'], out=u['out'], cr=u['cr'], cc=u['cc'],
                            model='m', dur_ms=1, qs='x', agent=None, mid='unattr'))
    return fj, hra_lib.Run(agents=agents, reqs=reqs, events={}, meta={}, t0=1000.0, t_end=1500.0)


class TestScopeMetrics(Base):
    def test_scope_phase(self):
        fj, run = _fixture_run()
        ph = hra_lib.phases(run)
        self.assertEqual([p['name'] for p in ph][:2], ['scope', 'design'])
        self.assertAlmostEqual(ph[0]['end'], 90 / 60)
        self.assertEqual(ph[0]['split'], {'scope': 1.0})
        _, base = self.load()
        self.assertNotIn('scope', [p['name'] for p in hra_lib.phases(base)])

    def test_token_efficiency(self):
        fj, run = _fixture_run()
        self.assertEqual(hra_lib.token_efficiency(run), fj['token_efficiency'])
        self.assertEqual({k: hra_lib.billable_tokens(v) for k, v in run.agents.items()}, fj['billable'])
        for a in run.agents.values():
            a.usage = {}
        self.assertIsNone(hra_lib.token_efficiency(run))
        _, dump = self.load()
        self.assertEqual(hra_lib.token_efficiency(dump), 0.9581)

    def test_scope_stats_no_telemetry(self):
        fj, run = _fixture_run()
        run.reqs = []
        ss = hra_lib.scope_stats(run)
        self.assertIsNone(ss['cost'])
        self.assertEqual(ss['tokens'], fj['billable']['ascopex1'])
        self.assertGreater(ss['tokens'], 0)

    def test_compare_scope_columns(self):
        import argparse
        import hra
        keys = ('scope_cost_usd', 'scope_wall_min', 'token_efficiency', 'scope_revisions', 'plan_l1_calls',
                'replan_count')
        dumps = []
        for name, scope_rev in (('before', None), ('after', 2)):
            root = self.root / name
            dump = fx.build(root)
            dumps.append(dump)
        lay, run = self.load()
        m = hra_lib.run_metrics(lay, run)
        self.assertEqual((m['scope_cost_usd'], m['scope_wall_min'], m['scope_revisions'], m['plan_l1_calls'],
                          m['replan_count']), (0.0, None, None, 2, 0))
        self.assertEqual(m['token_efficiency'], 0.9581)
        sj = Path(run.task_dir) / 'scope' / 'scope.json'
        sj.parent.mkdir(parents=True, exist_ok=True)
        sj.write_text(json.dumps({'revision': 3}), encoding='utf-8')
        self.assertEqual(hra_lib.run_metrics(lay, run)['scope_revisions'], 2)
        # a plan spawn after the first implement spawn is a re-plan
        run.agents['aplan2'] = hra_lib.Agent(aid='aplan2', type='plan', t0=run.agents[fx.AIDS['impl']].t0 + 10,
                                             t1=run.agents[fx.AIDS['impl']].t0 + 20)
        self.assertEqual(hra_lib.run_metrics(lay, run)['replan_count'], 1)
        data, md = hra.sub_compare(argparse.Namespace(dumps=[str(d) for d in dumps], work=None, ttl=3600))
        for k in keys:
            self.assertIn(k, md)
            self.assertIn(k, data['newtest9'])
        self.assertIn('| plan_l1_calls | 2 | 2 |', md)
        self.assertIn('| replan_count | 0 | 0 |', md)

    def test_grep_glob_results_keep_head(self):
        def use(tid, name):
            return {'type': 'assistant', 'uuid': 'a' + tid, 'timestamp': '2026-10-29T10:00:00Z',
                    'message': {'id': 'm' + tid, 'model': 'x', 'content': [
                        {'type': 'tool_use', 'id': tid, 'name': name, 'input': {}}]}}

        def res(tid, text, err=False):
            return {'type': 'user', 'uuid': 'u' + tid, 'timestamp': '2026-10-29T10:00:01Z',
                    'message': {'content': [{'type': 'tool_result', 'tool_use_id': tid, 'content': text,
                                             'is_error': err}]}}

        big = ''.join(chr(97 + (i // 7) % 26) for i in range(30000))
        recs = []
        for tid, name in (('g1', 'Grep'), ('g2', 'Glob'), ('r1', 'Read')):
            recs += [use(tid, name), res(tid, big)]
        recs += [use('e1', 'Grep'), res('e1', big, err=True)]
        p = self.root / 'agent.jsonl'
        p.write_text(''.join(json.dumps(r) + '\n' for r in recs), encoding='utf-8')
        ag = hra_lib._load_agent('AX', p, {})
        self.assertEqual(ag.results['g1'], (False, big[:20000]))
        self.assertEqual(ag.results['g2'], (False, big[:20000]))
        self.assertEqual(ag.results['r1'], (False, big[-800:]))
        self.assertEqual(ag.results['e1'], (True, big[:4000]))


if __name__ == '__main__':
    unittest.main()
