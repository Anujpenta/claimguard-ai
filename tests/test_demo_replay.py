"""The free demo: every demo claim must replay its recorded Gemini answer, offline.

A failure usually means the claims, policies, prompt, model, redaction or OCR output changed, so
the recordings no longer match. Run scripts/record_demo.py to record the missing answers.
"""

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from conftest import ROOT
from test_stage2_redaction import BILLS_DIR, needs_tesseract
from test_stage3_rag import POLICIES, Env, SpyModel, answer, env, last_event  # noqa: F401

from claimguard.rag.adjudicator import AdjudicationService
from claimguard.rag.chunker import load_policy
from claimguard.rag.embeddings import FakeEmbedder, ProviderError, build_embedder
from claimguard.rag.recordings import Recordings, ReplayEmbedder, ReplayModel
from claimguard.rag.retriever import index_policy
from claimguard.vault import Vault

pytestmark = pytest.mark.anyio

DEMO: list[dict[str, Any]] = json.loads(
    (ROOT / "fixtures/demo/claims.json").read_text("utf-8")
)["claims"]
RECORDINGS = ROOT / "fixtures/recordings/gemini.json"


@pytest.fixture
async def replay_env(env: Env) -> Env:  # noqa: F811
    settings = env.settings.model_copy(
        update={
            "gemini_provider": "replay",
            "gemini_api_key": None,
            "recordings_path": RECORDINGS,
        }
    )
    embedder = build_embedder(settings)
    assert embedder is not None
    async with env.stack.pool.acquire() as conn:
        for path in POLICIES:
            await index_policy(conn, load_policy(path), embedder)
    env.service = AdjudicationService.from_settings(settings, env.vault)
    return env


@needs_tesseract
@pytest.mark.parametrize("item", DEMO, ids=lambda item: item["id"])
async def test_demo_claim_replays_offline(replay_env: Env, item: dict[str, Any]) -> None:
    created = await replay_env.stack.client.post(
        "/claims", json=item["claim"], headers={"Idempotency-Key": str(uuid4())}
    )
    claim_id = created.json()["claim_id"]
    if "bill" in item:
        await replay_env.upload(claim_id, (BILLS_DIR / item["bill"]).read_bytes())
    await replay_env.submit(claim_id)
    await replay_env.work()
    claim = await replay_env.get(claim_id)

    expect = item["expect"]
    assert claim["status"] == expect["status"], last_event(claim)
    if "verdict" in expect:
        run = claim["latest_run"]
        assert run["verdict"] == expect["verdict"]
        assert expect["cites"] in run["cited_clause_ids"]
        assert "(recorded 20" in run["model_name"]
        assert (run["input_tokens"], float(run["estimated_cost_usd"])) == (0, 0.0)
    for part in item["claim"]["claimant_name"].split():
        assert part not in json.dumps(claim)


async def test_claim_without_a_recording_goes_to_a_human(replay_env: Env) -> None:
    claim = await replay_env.decide("I twisted my ankle while jogging and saw a doctor.")
    assert claim["status"] == "NEEDS_HUMAN_REVIEW"
    assert last_event(claim)["details"]["reason"] == "no_recording"


async def test_answers_match_across_claims_and_carry_the_right_tokens(tmp_path: Path) -> None:
    def payload(vault: Vault, amount: str = "10") -> tuple[dict[str, Any], str]:
        claim_id = uuid4()
        name, doctor = (vault.token(claim_id, *v) for v in (("CLAIMANT", "A"), ("PERSON", "B")))
        text = f"{name} saw {doctor}. {name} paid."
        return {"claim": {"narrative": text, "claimed_amount": amount}}, doctor

    vault = Vault("test-pepper-0123456789-0123456789-abcdef")
    first, doctor = payload(vault)
    recordings = Recordings(tmp_path / "r.json")
    live = SpyModel(answer("CLAUSE-1", rationale=f"{doctor} confirmed it."))
    await ReplayModel(recordings, "m", live).generate("rules", first)
    recordings.save()
    assert doctor not in (tmp_path / "r.json").read_text("utf-8")

    replay = ReplayModel(Recordings(tmp_path / "r.json"), "m")
    second, other_doctor = payload(vault)
    reply = await replay.generate("rules", second)
    assert json.loads(reply.text)["rationale"] == f"{other_doctor} confirmed it."
    # A different amount, prompt or model is a different question.
    for system, model, body in (
        ("rules", "m", payload(vault, "11")[0]),
        ("new rules", "m", second),
        ("rules", "m2", second),
    ):
        with pytest.raises(ProviderError, match="no_recording"):
            await ReplayModel(Recordings(tmp_path / "r.json"), model).generate(system, body)


async def test_recorded_vectors_survive_a_round_trip(tmp_path: Path) -> None:
    recordings = Recordings(tmp_path / "r.json")
    [vector] = await ReplayEmbedder(recordings, "m", FakeEmbedder()).embed_documents(["a fall"])
    recordings.save()
    replay = ReplayEmbedder(Recordings(tmp_path / "r.json"), "m")
    assert await replay.embed_documents(["a  fall |"]) == [vector]  # Stray OCR marks are ignored.
    assert vector == pytest.approx((await FakeEmbedder().embed_documents(["a fall"]))[0], abs=1e-6)
    with pytest.raises(ProviderError, match="no_recording"):
        await replay.embed_query("a fall")


def test_recordings_hold_no_names() -> None:
    text = RECORDINGS.read_text("utf-8")
    names = [part for item in DEMO for part in item["claim"]["claimant_name"].split()]
    assert [name for name in names if f" {name}" in text] == []
