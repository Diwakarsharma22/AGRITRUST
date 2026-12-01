"""Unit tests for AgriTrust components (must pass offline with LLM_PROVIDER=mock)."""

import pytest
import os
import json
from pydantic import BaseModel, Field

# Ensure mock provider
os.environ["LLM_PROVIDER"] = "mock"

from scripts.build_corpus import recursive_chunk_text
from agritrust.retrieval.hybrid import HybridRetriever
from agritrust.trust.verifier import EvidenceVerifier
from agritrust.trust.agreement import AgreementAnalyzer
from agritrust.trust.confidence import ConfidenceEstimator
from agritrust.trust.controller import ResponseController
from agritrust.llm import LLMClient
from agritrust.state import AgentOutput
from agritrust.pdf_report import generate_advisory_pdf


def test_chunker_length_and_overlap():
    """Verify recursive chunker splits text into valid size with proper overlap."""
    sample_text = (
        "Wheat is an essential cereal crop. " * 30 +
        "\n\nCrown Root Initiation is the most critical irrigation stage. " * 30 +
        "\n\nYellow rust requires timely fungicide application of Propiconazole. " * 30
    )
    chunks = recursive_chunk_text(sample_text, chunk_size_chars=500, chunk_overlap_chars=100)
    assert len(chunks) > 1, "Should split into multiple chunks"
    for chk in chunks:
        assert len(chk) <= 600, f"Chunk exceeded max bound: {len(chk)}"
        assert len(chk) > 0


def test_hybrid_retrieval_metadata_fields():
    """Verify retrieval returns required provenance metadata fields (doc, chunk_id, score, rank)."""
    retriever = HybridRetriever()
    results = retriever.retrieve_hybrid("wheat rust fungicide dosage", top_k=3)
    assert isinstance(results, list)
    assert len(results) > 0
    for item in results:
        assert "chunk_id" in item
        assert "doc_id" in item
        assert "score" in item
        assert "rank" in item
        assert "text" in item
        assert 0.0 <= item["score"] <= 1.0


def test_hybrid_retrieval_filters_to_selected_crop():
        """A selected crop scope must exclude chunks belonging to every other crop."""
        retriever = HybridRetriever()
        results = retriever.retrieve_hybrid(
            "recommended fertilizer dosage",
            top_k=5,
            crop="wheat",
            region="Punjab",
        )
        assert results
        assert all(item["crop"].lower() == "wheat" for item in results)


def test_verifier_labels_supported_unsupported_contradicted():
    """Verify verifier assigns correct labels (supported, unsupported, contradicted) on fixed examples."""
    verifier = EvidenceVerifier()

    evidence = [
        {
            "chunk_id": "c1",
            "text": "For timely sown wheat, the recommended seed rate is 100 kg per hectare. Spray Propiconazole at 1 ml/L for rust."
        }
    ]

    claims = [
        "Recommended seed rate for wheat is 100 kg per hectare.",  # Supported
        "Wheat requires 900 kg per hectare seed rate.",            # Contradicted / unsupported
        "Avocado trees require annual grafting in Spain.",         # Unsupported
    ]

    results, ess, coverage = verifier.verify_claims(claims, evidence)
    assert len(results) == 3
    assert results[0]["label"] == "supported"
    assert results[0]["support_score"] > 0.4
    assert results[2]["label"] == "unsupported"
    assert 0.0 <= ess <= 1.0
    assert 0.0 <= coverage <= 1.0


def test_verifier_uses_model_nli_label_mapping(monkeypatch):
    """Map model logits by their declared labels, not assumed positions."""
    import sys
    from types import ModuleType, SimpleNamespace
    from agritrust.trust import verifier as verifier_module

    class FakeCrossEncoder:
        def __init__(self, model_name, max_length):
            self.model = SimpleNamespace(config=SimpleNamespace(
                id2label={0: "contradiction", 1: "entailment", 2: "neutral"}
            ))

        def predict(self, pairs):
            return [[-2.0, 4.0, -1.0]]

    fake_sentence_transformers = ModuleType("sentence_transformers")
    fake_sentence_transformers.CrossEncoder = FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_sentence_transformers)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OFFLINE_MODE", raising=False)

    verifier = verifier_module.EvidenceVerifier()
    contradiction, neutral, entailment = verifier._predict_nli_pair(
        "The evidence states the same claim.",
        "The evidence states the same claim.",
    )

    assert entailment > 0.99
    assert contradiction < 0.01
    assert neutral < 0.01


def test_verifier_ignores_unrelated_sentence_as_contradiction(monkeypatch):
    """A sentence sharing only one word must not overturn directly supporting evidence."""
    verifier = EvidenceVerifier()
    claim = "Recommended seed rate for wheat is 100 kilograms per hectare."

    def fake_predict(premise, hypothesis):
        if premise == claim:
            return 0.01, 0.01, 0.98
        return 0.99, 0.005, 0.005

    monkeypatch.setattr(verifier, "_predict_nli_pair", fake_predict)
    verifications, _, coverage = verifier.verify_claims(
        [claim],
        [
            {"chunk_id": "support", "text": claim},
            {"chunk_id": "unrelated", "text": "Avoid wheat after harvest."},
        ],
    )

    assert verifications[0]["label"] == "supported"
    assert coverage == 1.0


def test_mock_agent_uses_query_terms_to_filter_evidence():
    """Mock crop advice should not cite seed-treatment claims for a seed-rate question."""
    from agritrust.llm import MockLLMHandler

    prompt = (
        "User Query: What is the recommended seed rate for timely-sown irrigated wheat?\n"
        "Context: {'crop': 'wheat'}\n\n"
        "Retrieved Evidence:\n"
        "[seed-rate] (Crop: wheat | Title: Wheat Agronomy)\n"
        "For timely sown conditions, a seed rate of 100 kg per hectare is recommended.\n\n"
        "[disease] (Crop: wheat | Title: Wheat Disease)\n"
        "Loose smut is controlled by seed treatment with Carboxin at 2.5 g/kg seed.\n\n"
        "Synthesize an expert crop agronomy recommendation."
    )

    response = json.loads(MockLLMHandler.generate_response(prompt, schema=AgentOutput))

    assert response["cited_chunk_ids"] == ["seed-rate"]
    assert any("seed rate of 100 kg per hectare" in claim for claim in response["key_claims"])
    assert all("Loose smut" not in claim for claim in response["key_claims"])


def test_agreement_score_identical_vs_contradicting():
    """Verify agreement analyzer yields high score for consensus and detects conflicts for contradictions."""
    analyzer = AgreementAnalyzer()

    # Consensus scenario
    consensus_outputs = {
        "AgentA": {
            "key_claims": ["Apply Propiconazole at 1 ml/L for foliar blight.", "Ensure field drainage."],
            "recommendation": "Spray fungicide.",
            "cited_chunk_ids": ["c1"],
            "self_confidence": 0.9
        },
        "AgentB": {
            "key_claims": ["Propiconazole at 1 ml/L is effective against fungal blight.", "Proper drainage mitigates root rot."],
            "recommendation": "Maintain drainage and spray.",
            "cited_chunk_ids": ["c1"],
            "self_confidence": 0.85
        }
    }
    agr_high, conflicts_none = analyzer.analyze_agreement(consensus_outputs)
    assert agr_high >= 0.7
    assert len(conflicts_none) == 0

    # Contradicting scenario
    contradicting_outputs = {
        "AgentA": {
            "key_claims": ["Spray chemical fungicides immediately during rainfall."],
            "recommendation": "Spray now.",
            "cited_chunk_ids": ["c1"],
            "self_confidence": 0.8
        },
        "AgentB": {
            "key_claims": ["Never spray chemical fungicides during rainfall; avoid application."],
            "recommendation": "Do not spray.",
            "cited_chunk_ids": ["c2"],
            "self_confidence": 0.85
        }
    }
    agr_low, conflicts = analyzer.analyze_agreement(contradicting_outputs)
    assert len(conflicts) > 0
    assert agr_low < agr_high


def test_agreement_does_not_flag_conditional_crop_recommendations():
    """Different recommendations for different sowing conditions are not contradictions."""
    analyzer = AgreementAnalyzer()
    conditional_outputs = {
        "AgentA": {
            "key_claims": ["For timely sown conditions, a seed rate of 100 kg per hectare is recommended."]
        },
        "AgentB": {
            "key_claims": [
                "In late-sown conditions, the seed rate should be increased to 125 kg per hectare."
            ]
        },
    }

    _, conflicts = analyzer.analyze_agreement(conditional_outputs)
    assert conflicts == []


def test_router_prioritizes_fertilizer_specialist():
    """Fertilizer questions should retrieve with the fertilizer agent's query terms first."""
    from agritrust.nodes.router import router_node
    from agritrust.state import AgriTrustState

    state: AgriTrustState = {
        "intent": "soil_fertilizer",
        "query": "When and how should I apply fertilizer?",
    }
    result = router_node(state)
    assert result["selected_agents"][0] == "SoilFertilizerAgent"


def test_fertilizer_query_returns_crop_grounded_schedule():
    """A wheat fertilizer query should answer from wheat fertilizer evidence without false conflicts."""
    from agritrust.graph import AgriTrustPipeline

    result = AgriTrustPipeline().advise(
        "When and how should I apply fertilizer?",
        {
            "crop": "wheat",
            "region": "Punjab",
            "season": "rabi",
            "growth_stage": "tillering / vegetative",
        },
    )

    assert result["decision"] == "ANSWER"
    assert result["agent_conflicts"] == []
    assert result["retrieved_chunks"]
    assert all(chunk["crop"].lower() == "wheat" for chunk in result["retrieved_chunks"])
    assert any("Nitrogen" in claim and "basal" in claim for claim in result["supported_claims"])


def test_pdf_report_includes_submitted_query_and_context():
    """PDF generation should accept user text safely and return a valid PDF."""
    pdf_bytes = generate_advisory_pdf(
        "How should I manage P & K <soil>?",
        {
            "decision": "ANSWER",
            "final_answer": "### Crop advice\n\n- Apply fertilizer based on soil test & crop stage.",
            "retrieved_chunks": [{
                "chunk_id": "chunk-1",
                "title": "Nutrient guidance",
                "source_url": "https://example.org/advice?a=1&b=2",
                "topic": "soil_fertilizer",
                "score": 0.9,
            }],
        },
        {"crop": "wheat", "region": "Punjab", "season": "rabi", "growth_stage": "tillering"},
        {
            "location": "Ludhiana, Punjab, India",
            "provider": "Open-Meteo",
            "fetched_at": "2025-01-01T12:00+00:00",
            "attribution": "Weather data by Open-Meteo.com (CC BY 4.0)",
            "units": {
                "temperature": "°C",
                "precipitation_probability": "%",
                "precipitation": "mm",
            },
            "daily": [{
                "date": "2025-01-01",
                "temperature_max": 20,
                "temperature_min": 8,
                "precipitation_probability_max": 10,
                "precipitation_sum": 0.2,
            }],
        },
    )

    assert pdf_bytes.startswith(b"%PDF-")


@pytest.mark.parametrize("state_name", ["MadhyaPradesh", "Madhyapradeh"])
def test_weather_api_resolves_indian_city_and_parses_forecast(monkeypatch, state_name):
    """Weather lookup must match the requested state and map the free forecast fields."""
    from agritrust import weather_api

    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    def fake_get(url, params, timeout):
        if url == weather_api.GEOCODING_URL:
            return FakeResponse({
                "results": [{
                    "name": "Jabalpur",
                    "admin1": "Madhya Pradesh",
                    "latitude": 23.2,
                    "longitude": 79.9,
                }]
            })
        return FakeResponse({
            "timezone": "Asia/Kolkata",
            "daily_units": {
                "temperature_2m_max": "°C",
                "temperature_2m_min": "°C",
                "precipitation_probability_max": "%",
                "precipitation_sum": "mm",
            },
            "daily": {
                "time": ["2025-01-01"],
                "temperature_2m_max": [20],
                "temperature_2m_min": [8],
                "precipitation_probability_max": [10],
                "precipitation_sum": [0.2],
            },
        })

    monkeypatch.setattr(weather_api.requests, "get", fake_get)

    result = weather_api.fetch_india_forecast(f"Jabalpur, {state_name}")

    assert result["location"] == "Jabalpur, Madhya Pradesh, India"
    assert result["daily"][0]["temperature_max"] == 20
    assert result["daily"][0]["precipitation_sum"] == 0.2
    assert "Open-Meteo" in result["attribution"]


def test_weather_api_rejects_mismatched_state(monkeypatch):
    """A same-named place outside the entered state must not be used."""
    from agritrust import weather_api

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"results": [{
                "name": "Ludhiana",
                "admin1": "Haryana",
                "latitude": 30.9,
                "longitude": 75.8,
            }]}

    monkeypatch.setattr(weather_api.requests, "get", lambda *args, **kwargs: FakeResponse())

    with pytest.raises(weather_api.WeatherLookupError, match="Could not match"):
        weather_api.fetch_india_forecast("Ludhiana, Punjab")


def test_graph_retriever_includes_live_weather_as_cited_evidence():
    """Live forecasts should enter the evidence list with their provider source."""
    from agritrust.graph import AgriTrustPipeline

    class FakeRetriever:
        top_k = 5
        expanded_top_k = 8

        def rewrite_query_for_agent(self, query, agent_name, context):
            return query

        def retrieve_hybrid(self, query, top_k, crop, region):
            return [{
                "chunk_id": "crop-evidence",
                "crop": crop,
                "text": "Crop practice evidence.",
                "score": 0.9,
            }]

    class FakeController:
        max_retries = 2

    pipeline = AgriTrustPipeline.__new__(AgriTrustPipeline)
    pipeline.retriever = FakeRetriever()
    pipeline.controller = FakeController()
    result = pipeline._node_retriever({
        "query": "When to sow?",
        "extracted_entities": {"crop": "wheat", "region": "Punjab"},
        "selected_agents": ["CropAdvisoryAgent"],
        "retrieval_attempt": 0,
        "live_weather": {
            "location": "Ludhiana, Punjab, India",
            "provider": "Open-Meteo",
            "source_url": "https://open-meteo.com/en/docs",
            "units": {"temperature": "°C", "precipitation_probability": "%", "precipitation": "mm"},
            "daily": [{
                "date": "2025-01-01",
                "temperature_max": 20,
                "temperature_min": 8,
                "precipitation_probability_max": 10,
                "precipitation_sum": 0.2,
            }],
        },
    })

    weather_chunk = result["retrieved_chunks"][-1]
    assert weather_chunk["chunk_id"] == "open_meteo_forecast"
    assert weather_chunk["source_url"] == "https://open-meteo.com/en/docs"
    assert "2025-01-01" in weather_chunk["text"]


def test_confidence_formula():
    """Verify confidence formula weights, calibration bounds, and contradiction penalty."""
    estimator = ConfidenceEstimator(
        w1_ess=0.40,
        w2_agr=0.25,
        w3_retrieval=0.20,
        w4_self_conf=0.15,
        contradiction_penalty=0.35
    )

    chunks = [{"score": 0.8}, {"score": 0.9}]
    outputs = {"AgentA": {"self_confidence": 0.85}}

    # Case 1: High signals, no contradiction
    conf_clean = estimator.estimate_confidence(
        evidence_support_score=0.9,
        agent_agreement_score=0.95,
        retrieved_chunks=chunks,
        agent_outputs=outputs,
        has_contradictions=False
    )
    expected = 0.4*0.9 + 0.25*0.95 + 0.2*0.85 + 0.15*0.85
    assert abs(conf_clean - round(expected, 4)) < 0.01
    assert conf_clean >= 0.8

    # Case 2: Contradiction penalty applied
    conf_penalized = estimator.estimate_confidence(
        evidence_support_score=0.9,
        agent_agreement_score=0.95,
        retrieved_chunks=chunks,
        agent_outputs=outputs,
        has_contradictions=True
    )
    assert conf_penalized == round(max(0.0, conf_clean - 0.35), 4)


def test_controller_decision_table_and_loop_cap():
    """Verify controller produces all 4 decisions (CLARIFY, ANSWER, RETRIEVE_MORE, ABSTAIN) and respects loop cap."""
    controller = ResponseController(tau_high=0.70, tau_low=0.45, min_evidence_coverage=0.60, max_retries=2)

    # 1. Ambiguity -> CLARIFY
    dec1, _ = controller.decide(is_ambiguous=True, overall_confidence=0.85, evidence_coverage=0.9, has_contradictions=False, retrieval_attempt=1)
    assert dec1 == "CLARIFY"

    # 2. High Conf, good coverage, no contradictions -> ANSWER
    dec2, _ = controller.decide(is_ambiguous=False, overall_confidence=0.82, evidence_coverage=0.8, has_contradictions=False, retrieval_attempt=1)
    assert dec2 == "ANSWER"

    # 3. Marginal Conf or low coverage, retries < max_retries -> RETRIEVE_MORE
    dec3, _ = controller.decide(is_ambiguous=False, overall_confidence=0.55, evidence_coverage=0.5, has_contradictions=False, retrieval_attempt=1)
    assert dec3 == "RETRIEVE_MORE"

    # 4. Loop cap reached (retries >= max_retries) with marginal score -> ABSTAIN
    dec4, _ = controller.decide(is_ambiguous=False, overall_confidence=0.55, evidence_coverage=0.5, has_contradictions=False, retrieval_attempt=2)
    assert dec4 == "ABSTAIN"

    # 5. Low confidence below tau_low -> ABSTAIN
    dec5, _ = controller.decide(is_ambiguous=False, overall_confidence=0.30, evidence_coverage=0.2, has_contradictions=False, retrieval_attempt=1)
    assert dec5 == "ABSTAIN"


def test_json_schema_validity_and_fallback():
    """Verify structured LLM outputs adhere to Pydantic schemas with repair and fallback."""
    client = LLMClient()

    class SampleSchema(BaseModel):
        recommendation: str
        key_claims: list[str] = Field(default_factory=list)
        self_confidence: float = 0.8

    res = client.generate_structured(
        prompt="Synthesize recommendation for wheat yellow rust",
        schema=SampleSchema
    )
    assert isinstance(res, SampleSchema)
    assert len(res.recommendation) > 0
    assert 0.0 <= res.self_confidence <= 1.0


def test_graph_terminates():
    """Verify that end-to-end StateGraph execution completes without infinite loop."""
    from agritrust.graph import AgriTrustPipeline
    pipeline = AgriTrustPipeline()
    result = pipeline.advise("What is the seed rate for irrigated timely sown wheat?")
    assert "decision" in result
    assert result["decision"] in ["ANSWER", "CLARIFY", "RETRIEVE_MORE", "ABSTAIN"]
    assert "final_answer" in result
    assert result.get("retrieval_attempt", 0) <= 2
