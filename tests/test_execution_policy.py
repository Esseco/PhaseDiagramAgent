import unittest

from phase_agent.configuration.session.apply_config_revision import apply_config_revision
from phase_agent.configuration.session.confirm_config_snapshot import confirm_config_snapshot
from phase_agent.configuration.session.create_config_draft import create_config_draft
from phase_agent.configuration.defaults.default_layered_search_config import (
    default_layered_search_config,
)
from phase_agent.tools.dispatch.create_tool_registry import create_tool_registry
from phase_agent.tools.workflows.run_tool_step import run_tool_step
from tests.test_decision_team import with_specialists


class ExecutionPolicyTest(unittest.TestCase):
    def setUp(self):
        session = create_config_draft(default_layered_search_config())
        session = apply_config_revision(
            session,
            {
                "calculation.mlip_version": "m1",
                "dft.parameters": {"encut": 520},
                "convergence.hull_tolerance": 0.01,
                "convergence.minimum_dft_validations": 1,
                "convergence.coverage_threshold": 0.9,
            },
        )
        self.session = confirm_config_snapshot(session, user_confirmed=True)
        self.agent = with_specialists(self._agent)
        self.calls = []
        self.registry = create_tool_registry(
            {
                "check_convergence": self._handler,
                "run_calculation_stage": self._handler,
            }
        )

    def _handler(self, *, action, context):
        self.calls.append(action)
        return {"converged": False, "budget_exhausted": False}

    @staticmethod
    def _agent(_):
        return {
            "analysis": "No active task; inspect convergence first.",
            "tool": "check_convergence",
            "target_ids": [],
            "parameters": {},
            "budget": 0.0,
            "reason": "check stop conditions",
            "expected_purpose": "decide whether another round is needed",
        }

    def test_interactive_approve_is_two_step_and_audited(self):
        proposed = run_tool_step(
            None,
            self.session,
            registry=self.registry,
            agent_client=self.agent,
            execution_mode="interactive",
            invocation_id="interactive-1",
        )
        self.assertEqual(proposed["status"], "awaiting_approval")
        self.assertEqual(self.calls, [])
        self.assertIn("current_state_analysis", proposed["agent_proposal"])
        self.assertIn("calculation_plan", proposed["agent_proposal"])
        self.assertIn("remaining_after", proposed["agent_proposal"]["estimated_cost"])
        approved = run_tool_step(
            proposed["state"],
            self.session,
            registry=self.registry,
            execution_mode="interactive",
            human_feedback="approve",
            invocation_id="interactive-1",
        )
        self.assertEqual(approved["status"], "completed")
        self.assertEqual(len(self.calls), 1)
        record = approved["state"]["action_records"][0]
        self.assertEqual(record["human_feedback"]["decision"], "approve")
        self.assertIsNotNone(record["execution_result"])

    def test_interactive_modify_is_revalidated(self):
        agent = lambda _: {
            "tool": "run_calculation_stage",
            "stage": "dft_single_point",
            "task_key": "T1",
            "target_ids": ["S1"],
            "parameters": {"encut": 520},
            "budget": 1.0,
            "reason": "validate candidate",
        }
        options = dict(
            registry=self.registry, agent_client=with_specialists(agent),
            execution_mode="interactive", invocation_id="interactive-2",
        )
        blocked = run_tool_step(None, self.session, **options)
        self.assertEqual(blocked["status"], "rejected")
        self.assertIn("initial_relax_mc_required", blocked["validation"]["errors"])
        self.assertFalse(blocked["state"].get("pending_execution_policies"))
        prior = {"task_id": "prior", "stage": "dft_single_point", "status": "completed"}
        proposed = run_tool_step({"tasks": [prior]}, self.session, **options)
        self.assertEqual(proposed["status"], "awaiting_approval")
        feedback = {
            "decision": "modify",
            "comment": "调整参数\napprove",
            "modifications": {"parameters": {"encut": 300}},
        }
        modified = run_tool_step(
            proposed["state"],
            self.session,
            registry=self.registry,
            execution_mode="interactive",
            human_feedback=feedback,
            invocation_id="interactive-2",
        )
        self.assertEqual(modified["status"], "rejected")
        self.assertIn("simulation_plan_stale_action", modified["reason"])
        self.assertIn("interactive-2", modified["state"]["pending_execution_policies"])
        # Frozen-plan validation stops first. Check the same edit at the DFT policy boundary.
        from phase_agent.policies.execution_policy import apply_execution_policy
        from phase_agent.policies.validate_tool_action import validate_tool_action

        policy = apply_execution_policy(
            proposed["agent_proposal"], execution_mode="interactive", human_feedback=feedback
        )
        validation = validate_tool_action(
            policy["final_action"], proposed["state"], self.session, self.registry
        )
        self.assertFalse(validation["valid"])
        self.assertIn("dft_parameter_override", validation["errors"])
        self.assertEqual(self.calls, [])

    def test_comment_revises_proposal_and_still_requires_approval(self):
        proposed = run_tool_step(
            None,
            self.session,
            registry=self.registry,
            agent_client=self.agent,
            execution_mode="interactive",
            invocation_id="revise-1",
        )
        revised_agent = lambda payload: {
            "tool": "check_convergence",
            "parameters": {"detail": "more"},
            "budget": 0,
            "reason": f"按意见修订：{payload['human_comment']}",
            "expected_purpose": "更详细检查",
        }
        revised = run_tool_step(
            proposed["state"],
            self.session,
            registry=self.registry,
            agent_client=with_specialists(revised_agent),
            execution_mode="interactive",
            human_feedback={"decision": "comment", "comment": "请增加检查细节"},
            invocation_id="revise-1",
        )
        self.assertEqual(revised["status"], "awaiting_approval")
        self.assertEqual(revised["revision"], 1)
        self.assertEqual(self.calls, [])
        approved = run_tool_step(
            revised["state"],
            self.session,
            registry=self.registry,
            execution_mode="interactive",
            human_feedback={"decision": "approve", "comment": "已检查\n同意"},
            invocation_id="revise-1",
        )
        self.assertEqual(approved["status"], "completed")
        self.assertEqual(len(self.calls), 1)

    def test_empty_llm_revision_preserves_valid_proposal(self):
        proposed = run_tool_step(
            None,
            self.session,
            registry=self.registry,
            agent_client=self.agent,
            execution_mode="interactive",
            invocation_id="revise-empty",
        )
        revised = run_tool_step(
            proposed["state"],
            self.session,
            registry=self.registry,
            agent_client=lambda payload: {"reason": "没有动作"},
            execution_mode="interactive",
            human_feedback={"decision": "comment", "comment": "地址是 E:\\0-FM-PhaseDiagram"},
            invocation_id="revise-empty",
        )
        self.assertEqual(revised["status"], "rejected")
        stored = revised["state"]["pending_execution_policies"]["revise-empty"]
        self.assertEqual(stored["agent_proposal"], proposed["agent_proposal"])
        self.assertIn("修订失败", revised["reason"])
        self.assertIsNone(revised.get("execution_result"))

    def test_formal_revision_gets_stable_task_key(self):
        from phase_agent.agents.strategic.revise_tool_proposal import revise_tool_proposal

        proposal = {"raw_action": {"tool": "generate_branches", "task_key": "original"}}
        agent = lambda payload: {
            "tool": "prepare_dedup_batch",
            "parameters": {},
            "reason": "准备",
            "budget": 0,
        }
        first = revise_tool_proposal(
            proposal,
            "准备去重",
            state={},
            allowed_tools=["prepare_dedup_batch"],
            agent_client=agent,
        )
        second = revise_tool_proposal(
            proposal,
            "准备去重",
            state={},
            allowed_tools=["prepare_dedup_batch"],
            agent_client=agent,
        )
        self.assertEqual(first["revision_status"], "revised")
        self.assertEqual(first["action"]["task_key"], second["action"]["task_key"])

    def test_h_limit_feedback_uses_generator_parameter(self):
        from phase_agent.agents.strategic.revise_tool_proposal import revise_tool_proposal

        proposal = {"raw_action": {"tool": "generate_branches", "task_key": "original"}}
        agent = lambda payload: {
            "tool": "generate_branches",
            "parameters": {"h_upper_bound": 12, "max_H": 12},
            "reason": "H ≤ 12",
            "budget": 0,
        }
        revised = revise_tool_proposal(
            proposal,
            "H首轮上限设为12",
            state={},
            allowed_tools=["generate_branches"],
            agent_client=agent,
        )
        self.assertEqual(revised["revision_status"], "user_generation_limits_applied")
        self.assertEqual(revised["action"]["parameters"], {"max_det_H": 12})

    def test_mc_action_cannot_exceed_confirmed_per_round_limit(self):
        self.session["confirmed_snapshot"]["config"]["budgets"]["enforcement"] = "hard"
        from phase_agent.policies.validate_tool_action import validate_tool_action

        registry = create_tool_registry({"allocate_mc_bohb": self._handler})
        action = {
            "tool": "allocate_mc_bohb",
            "task_key": "mc-budget-check",
            "target_ids": ["B1"],
            "parameters": {
                "mc_budget": self.session["confirmed_snapshot"]["config"]["round_strategy"][
                    "maximum_mc_budget"
                ]
                + 1,
                "exploration_fraction": 0.1,
            },
            "budget": 0,
            "reason": "test budget guard",
            "expected_purpose": "ensure cap",
        }
        result = validate_tool_action(action, {}, self.session, registry)
        self.assertFalse(result["valid"])
        self.assertIn("mc_budget_exceeds_configured_maximum", result["errors"])

    def test_approve_without_final_approval_comment_is_rejected(self):
        proposed = run_tool_step(
            None,
            self.session,
            registry=self.registry,
            agent_client=self.agent,
            execution_mode="interactive",
            invocation_id="strict-approval",
        )
        with self.assertRaisesRegex(ValueError, "comment"):
            run_tool_step(
                proposed["state"],
                self.session,
                registry=self.registry,
                execution_mode="interactive",
                human_feedback={"decision": "approve", "comment": "看起来可以"},
                invocation_id="strict-approval",
            )

    def test_reject_dry_run_autonomous_and_replay(self):
        proposed = run_tool_step(
            None,
            self.session,
            registry=self.registry,
            agent_client=self.agent,
            execution_mode="interactive",
            invocation_id="reject-1",
        )
        rejected = run_tool_step(
            proposed["state"],
            self.session,
            registry=self.registry,
            execution_mode="interactive",
            human_feedback={"decision": "reject", "comment": "not now"},
            invocation_id="reject-1",
        )
        self.assertEqual(rejected["status"], "rejected_by_user")
        dry_run = run_tool_step(
            None,
            self.session,
            registry=self.registry,
            agent_client=self.agent,
            execution_mode="dry_run",
        )
        self.assertEqual(dry_run["status"], "planned_only")
        autonomous = run_tool_step(
            None,
            self.session,
            registry=self.registry,
            agent_client=self.agent,
            execution_mode="autonomous",
        )
        self.assertEqual(autonomous["status"], "completed")
        replay = run_tool_step(
            None,
            self.session,
            registry=self.registry,
            execution_mode="replay",
            replay_record=autonomous["state"]["action_records"][0],
        )
        self.assertEqual(replay["status"], "completed")
        self.assertTrue(replay["validation"]["valid"])

    def test_empty_run_rebinds_to_newly_confirmed_config(self):
        old_state = {
            "confirmed_config_version": "old-config",
            "confirmed_config": {"old": True},
            "tasks": [],
            "branch_candidates": [],
            "budget_usage": {"total_relative_cost": 0.0, "stages": {}},
        }
        result = run_tool_step(
            old_state,
            self.session,
            registry=self.registry,
            agent_client=self.agent,
            execution_mode="dry_run",
        )
        expected = self.session["confirmed_snapshot"]["config_version"]
        self.assertEqual(result["state"]["confirmed_config_version"], expected)
        self.assertTrue(result["validation"]["valid"])

    def test_populated_run_does_not_rebind_config_version(self):
        old_state = {
            "confirmed_config_version": "old-config",
            "confirmed_config": {"old": True},
            "tasks": [{"task_id": "T1", "status": "completed"}],
            "budget_usage": {"total_relative_cost": 1.0, "stages": {"simple_check": {"tasks": 1}}},
        }
        result = run_tool_step(
            old_state,
            self.session,
            registry=self.registry,
            agent_client=self.agent,
            execution_mode="dry_run",
        )
        self.assertEqual(result["state"]["confirmed_config_version"], "old-config")
        self.assertEqual(result["status"], "configuration_version_mismatch")
        self.assertIsNone(result["validation"])


if __name__ == "__main__":
    unittest.main()
