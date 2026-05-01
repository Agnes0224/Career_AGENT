from storage.memory_store import MemoryStore


def test_memory_store_persists_recommendations_and_feedback(tmp_path):
    store = MemoryStore(tmp_path / "test.db")
    store.save_recommendations(
        [{"html_url": "https://github.com/a/b", "full_name": "a/b", "final_score": 8.1}],
        "AI Agent Intern",
    )
    store.save_feedback("https://github.com/c/d", "rejected", {"reason": "too similar"})
    store.upsert_preference_rule("prefer_recent", True)
    context = store.load_context()
    assert "https://github.com/a/b" in context["recommended_repo_urls"]
    assert "https://github.com/c/d" in context["rejected_repo_urls"]
    assert context["preference_rules"]["prefer_recent"] is True

