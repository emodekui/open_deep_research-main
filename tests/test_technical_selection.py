import os
import unittest
from unittest.mock import patch

from open_deep_research.configuration import Configuration
from open_deep_research.selection import (
    CandidateAssessment,
    CriterionAssessment,
    SelectionAssessment,
    SelectionCandidate,
    SelectionCriterion,
    TechnicalSelectionFrame,
    find_high_impact_evidence_gaps,
    normalize_frame,
    rank_selection,
    validate_assessment_evidence,
)
from open_deep_research.utils import (
    get_api_key_for_model,
    get_model_runtime_config,
    get_structured_output_method,
)


class TechnicalSelectionTests(unittest.TestCase):
    def setUp(self):
        self.frame = TechnicalSelectionFrame(
            decision="在线服务数据库选型",
            scenario="需要低延迟事务处理",
            constraints=["必须支持现有 PostgreSQL 客户端"],
            assumptions=[],
            candidates=[
                SelectionCandidate(id="", name="方案 A", summary="关系型数据库"),
                SelectionCandidate(id="", name="方案 B", summary="兼容数据库"),
            ],
            criteria=[
                SelectionCriterion(id="", name="延迟", weight=3, rationale="交互请求"),
                SelectionCriterion(id="", name="运维成本", weight=3, rationale="小团队维护"),
                SelectionCriterion(id="", name="扩展性", weight=1, rationale="负载增长"),
                SelectionCriterion(id="", name="生态兼容", weight=1, rationale="现有依赖"),
            ],
        )
        normalize_frame(self.frame)

    def test_weight_sensitivity_is_reported(self):
        assessment = SelectionAssessment(
            candidates=[
                CandidateAssessment(
                    candidate_id="C1",
                    constraint_status="pass",
                    constraint_rationale="满足客户端约束",
                    scores=[
                        CriterionAssessment(criterion_id="K1", score=5, confidence="high", evidence=["[D1]"], rationale="低延迟"),
                        CriterionAssessment(criterion_id="K2", score=2, confidence="medium", evidence=["[W1]"], rationale="需要维护"),
                        CriterionAssessment(criterion_id="K3", score=4, confidence="high", evidence=["[W5]"], rationale="容易扩展"),
                        CriterionAssessment(criterion_id="K4", score=4, confidence="high", evidence=["[W6]"], rationale="生态良好"),
                    ],
                ),
                CandidateAssessment(
                    candidate_id="C2",
                    constraint_status="pass",
                    constraint_rationale="满足客户端约束",
                    scores=[
                        CriterionAssessment(criterion_id="K1", score=2, confidence="high", evidence=["[W2]"], rationale="延迟偏高"),
                        CriterionAssessment(criterion_id="K2", score=5, confidence="high", evidence=["[W3]"], rationale="托管运维"),
                        CriterionAssessment(criterion_id="K3", score=3, confidence="high", evidence=["[W7]"], rationale="可扩展"),
                        CriterionAssessment(criterion_id="K4", score=4, confidence="high", evidence=["[W8]"], rationale="兼容"),
                    ],
                ),
            ]
        )

        result = rank_selection(self.frame, assessment)

        self.assertEqual(result["robustness"]["weight_scenarios"], 8)
        self.assertFalse(result["robustness"]["stable"])
        self.assertLess(result["robustness"]["top_scenario_share"], 1)

    def test_failed_hard_constraint_makes_candidate_ineligible(self):
        assessment = SelectionAssessment(
            candidates=[
                CandidateAssessment(
                    candidate_id="C1",
                    constraint_status="fail",
                    constraint_rationale="不支持现有客户端",
                    scores=[
                        CriterionAssessment(criterion_id="K1", score=5, confidence="high", evidence=["[W1]"], rationale="快"),
                        CriterionAssessment(criterion_id="K2", score=5, confidence="high", evidence=["[W2]"], rationale="省事"),
                        CriterionAssessment(criterion_id="K3", score=5, confidence="high", evidence=["[W5]"], rationale="扩展性好"),
                        CriterionAssessment(criterion_id="K4", score=5, confidence="high", evidence=["[W6]"], rationale="兼容"),
                    ],
                ),
                CandidateAssessment(
                    candidate_id="C2",
                    constraint_status="pass",
                    constraint_rationale="满足约束",
                    scores=[
                        CriterionAssessment(criterion_id="K1", score=3, confidence="high", evidence=["[W3]"], rationale="足够快"),
                        CriterionAssessment(criterion_id="K2", score=3, confidence="high", evidence=["[W4]"], rationale="可维护"),
                        CriterionAssessment(criterion_id="K3", score=3, confidence="high", evidence=["[W7]"], rationale="扩展性足够"),
                        CriterionAssessment(criterion_id="K4", score=3, confidence="high", evidence=["[W8]"], rationale="兼容"),
                    ],
                ),
            ]
        )

        ranking = rank_selection(self.frame, assessment)["ranking"]

        self.assertEqual(ranking[0]["candidate_id"], "C2")
        self.assertFalse(next(item for item in ranking if item["candidate_id"] == "C1")["eligible"])

    def test_high_weight_cells_without_citations_become_research_gaps(self):
        self.frame.criteria[0].weight = 5
        assessment = SelectionAssessment(
            candidates=[
                CandidateAssessment(
                    candidate_id="C1",
                    constraint_status="uncertain",
                    constraint_rationale="资料不足",
                    scores=[CriterionAssessment(criterion_id="K1", score=3, confidence="low", rationale="估计")],
                )
            ]
        )

        gaps = find_high_impact_evidence_gaps(self.frame, assessment)

        self.assertTrue(any("方案 A" in gap and "延迟" in gap for gap in gaps))

    def test_uncited_constraint_claim_is_not_treated_as_pass(self):
        assessment = SelectionAssessment(
            candidates=[
                CandidateAssessment(
                    candidate_id="C1",
                    constraint_status="pass",
                    constraint_rationale="模型声称满足要求",
                    constraint_evidence=["无需来源"],
                    scores=[],
                )
            ]
        )

        validated = validate_assessment_evidence(assessment, "仅有一般说明。", [], self.frame.constraints)
        result = rank_selection(self.frame, validated)

        self.assertEqual(validated.candidates[0].constraint_status, "uncertain")
        self.assertFalse(result["ranking"][0]["eligible"])

    def test_direct_attachment_evidence_is_valid_without_research_notes(self):
        assessment = SelectionAssessment(candidates=[CandidateAssessment(
            candidate_id="C1", constraint_status="pass", constraint_rationale="附件包含验证结果",
            constraint_evidence=["[D1] 兼容性测试通过"],
            scores=[CriterionAssessment(
                criterion_id="K1", score=4, confidence="medium", rationale="附件测试记录",
                evidence=["[D1] P95 80 ms", "[D99] 不存在的资料", "https://invented.test/benchmark"],
            )],
        )])
        validated = validate_assessment_evidence(
            assessment, "", [{"citation_id": "D1", "content": "模拟测试：P95 80 ms，兼容性通过。"}],
            self.frame.constraints,
        )
        self.assertEqual(validated.candidates[0].constraint_status, "pass")
        self.assertEqual(validated.candidates[0].constraint_evidence, ["[D1] 兼容性测试通过"])
        self.assertEqual(validated.candidates[0].scores[0].evidence, ["[D1] P95 80 ms"])

    def test_empty_attachment_does_not_validate_a_citation(self):
        assessment = SelectionAssessment(candidates=[CandidateAssessment(
            candidate_id="C1", constraint_status="pass", constraint_rationale="声称通过",
            constraint_evidence=["[D1] 通过"], scores=[],
        )])
        validated = validate_assessment_evidence(
            assessment, "", [{"citation_id": "D1", "content": " "}], self.frame.constraints,
        )
        self.assertEqual(validated.candidates[0].constraint_status, "uncertain")

    def test_web_citations_survive_markdown_and_chinese_punctuation(self):
        url = "https://cloud.tencent.com/document/product/409/49577?region=cn#backup"
        supported = f"官方说明（{url}）；来源记录（tool_call_id: call-1）。"
        unsupported = url.replace("region=cn", "region=us")
        assessment = SelectionAssessment(candidates=[CandidateAssessment(
            candidate_id="C1", constraint_status="pass", constraint_rationale="官方文档确认",
            constraint_evidence=[supported, unsupported],
            scores=[CriterionAssessment(
                criterion_id="K1", score=4, confidence="medium", rationale="官方规格",
                evidence=[supported, unsupported, "[D99]"],
            )],
        )])
        validated = validate_assessment_evidence(
            assessment, f"**证据：{url}:** 官方规格。", [], self.frame.constraints,
        )
        self.assertEqual(validated.candidates[0].constraint_status, "pass")
        self.assertEqual(validated.candidates[0].constraint_evidence, [supported])
        self.assertEqual(validated.candidates[0].scores[0].evidence, [supported])

    def test_candidate_passes_when_decision_has_no_hard_constraints(self):
        self.frame.constraints = []
        assessment = SelectionAssessment(
            candidates=[
                CandidateAssessment(
                    candidate_id="C1",
                    constraint_status="uncertain",
                    constraint_rationale="无约束可核对",
                    scores=[
                        CriterionAssessment(
                            criterion_id=f"K{i}",
                            score=4,
                            confidence="high",
                            evidence=[f"https://example.com/source-{i}"],
                            rationale="可比证据",
                        )
                        for i in range(1, 5)
                    ],
                )
            ]
        )

        validated = validate_assessment_evidence(
            assessment,
            " ".join(f"https://example.com/source-{i}." for i in range(1, 5)),
            [],
            [],
        )
        result = rank_selection(self.frame, validated)

        self.assertEqual(validated.candidates[0].constraint_status, "pass")
        self.assertTrue(result["ranking"][0]["eligible"])


class DeepSeekConfigurationTests(unittest.TestCase):
    def test_structured_output_uses_tool_calling_for_deepseek(self):
        self.assertEqual(get_structured_output_method("deepseek:deepseek-chat"), "function_calling")
        self.assertEqual(get_structured_output_method("openai:gpt-4.1"), "json_schema")

    def test_deepseek_uses_openai_compatible_runtime(self):
        with patch.dict(
            os.environ,
            {"MODEL_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "test-key"},
            clear=True,
        ):
            config = Configuration.from_runnable_config({})
            runtime = get_model_runtime_config(config.research_model, {}, 4096)

        self.assertEqual(runtime["model"], "openai:deepseek-chat")
        self.assertEqual(runtime["api_key"], "test-key")
        self.assertEqual(runtime["base_url"], "https://api.deepseek.com")
        self.assertEqual(runtime["extra_body"], {"thinking": {"type": "disabled"}})
        self.assertEqual(runtime["max_tokens"], 4096)

    def test_deepseek_provider_sets_all_model_roles_and_reads_key(self):
        with patch.dict(
            os.environ,
            {"MODEL_PROVIDER": "deepseek", "DEEPSEEK_MODEL": "deepseek-chat", "DEEPSEEK_API_KEY": "test-key"},
            clear=True,
        ):
            config = Configuration.from_runnable_config({})
            key = get_api_key_for_model(config.research_model, {})

        self.assertEqual(config.research_model, "deepseek:deepseek-chat")
        self.assertEqual(config.final_report_model, "deepseek:deepseek-chat")
        self.assertEqual(key, "test-key")

    def test_deepseek_key_can_be_supplied_through_langgraph_config(self):
        with patch.dict(os.environ, {"GET_API_KEYS_FROM_CONFIG": "true"}, clear=True):
            key = get_api_key_for_model(
                "deepseek:deepseek-chat",
                {"configurable": {"apiKeys": {"DEEPSEEK_API_KEY": "config-key"}}},
            )

        self.assertEqual(key, "config-key")

    def test_deepseek_provider_replaces_only_unmodified_default_model_roles(self):
        with patch.dict(os.environ, {"MODEL_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "test-key"}, clear=True):
            config = Configuration.from_runnable_config(
                {
                    "configurable": {
                        "research_model": "openai:gpt-4.1",
                        "final_report_model": "openai:custom-report-model",
                    }
                }
            )

        self.assertEqual(config.research_model, "deepseek:deepseek-chat")
        self.assertEqual(config.summarization_model, "deepseek:deepseek-chat")
        self.assertEqual(config.final_report_model, "openai:custom-report-model")

    def test_ds_alias_uses_selected_vendor_model(self):
        with patch.dict(
            os.environ,
            {"MODEL_PROVIDER": "ds", "DEEPSEEK_MODEL": "deepseek-flash"},
            clear=True,
        ):
            config = Configuration.from_runnable_config({})

        self.assertEqual(config.research_model, "deepseek:deepseek-flash")
        self.assertEqual(config.final_report_model, "deepseek:deepseek-flash")

    def test_mimo_provider_uses_configurable_openai_compatible_endpoint(self):
        with patch.dict(
            os.environ,
            {
                "MODEL_PROVIDER": "mimo",
                "MIMO_MODEL": "mimo-flash-test",
                "MIMO_API_KEY": "test-key",
                "MIMO_BASE_URL": "https://mimo.example.test/v1",
            },
            clear=True,
        ):
            config = Configuration.from_runnable_config({})
            runtime = get_model_runtime_config(config.research_model, {}, 4096)

        self.assertEqual(config.research_model, "mimo:mimo-flash-test")
        self.assertEqual(runtime["model"], "openai:mimo-flash-test")
        self.assertEqual(runtime["api_key"], "test-key")
        self.assertEqual(runtime["base_url"], "https://mimo.example.test/v1")
        self.assertEqual(runtime["max_tokens"], 4096)
        self.assertEqual(get_structured_output_method(config.research_model), "function_calling")

    def test_mimo_requires_model_and_base_url(self):
        with patch.dict(os.environ, {"MODEL_PROVIDER": "mimo", "MIMO_API_KEY": "test-key"}, clear=True):
            with self.assertRaisesRegex(ValueError, "MIMO_MODEL"):
                Configuration.from_runnable_config({})

        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "MIMO_BASE_URL"):
                get_model_runtime_config("mimo:mimo-flash-test", {}, 4096)

    def test_provider_default_model_can_be_overridden_per_role(self):
        with patch.dict(
            os.environ,
            {
                "MODEL_PROVIDER": "mimo",
                "MIMO_MODEL": "mimo-pro-test",
                "MIMO_BASE_URL": "https://mimo.example.test/v1",
                "RESEARCH_MODEL": "mimo:mimo-flash-test",
            },
            clear=True,
        ):
            config = Configuration.from_runnable_config({})

        self.assertEqual(config.research_model, "mimo:mimo-flash-test")
        self.assertEqual(config.final_report_model, "mimo:mimo-pro-test")

    def test_openai_model_environment_value_sets_default_roles(self):
        with patch.dict(
            os.environ,
            {"MODEL_PROVIDER": "openai", "OPENAI_MODEL": "gpt-test-model"},
            clear=True,
        ):
            config = Configuration.from_runnable_config({})

        self.assertEqual(config.research_model, "openai:gpt-test-model")
        self.assertEqual(config.summarization_model, "openai:gpt-test-model")

    def test_deepseek_api_url_is_supported_as_legacy_base_url_name(self):
        with patch.dict(
            os.environ,
            {
                "MODEL_PROVIDER": "ds",
                "DEEPSEEK_API_URL": "https://ds.example.test/v1",
            },
            clear=True,
        ):
            config = Configuration.from_runnable_config({})
            runtime = get_model_runtime_config(config.research_model, {}, 4096)

        self.assertEqual(runtime["base_url"], "https://ds.example.test/v1")


if __name__ == "__main__":
    unittest.main()
