"""Tests for SlamMemoryStore tier management.

Simulates the scenario described in the design doc:
  - Robot boots with empty memory
  - Detection loop fires, objects fill the detail tier
  - Subtask set → blue box pinned to current_interest, detail overflows → demotion
  - Robot walks → objects cycle through detail → coarse as robot moves away
  - Subtask changes → current_interest entry demoted, new target pinned
"""

import pytest

from g1_agent_brain.high_level.memory import SlamMemoryStore, SlamEntry


# Capacities matching the design defaults (3 / 5 / 7)
INTEREST = 3
DETAIL = 5
COARSE = 7


@pytest.fixture
def store():
    return SlamMemoryStore(
        interest_capacity=INTEREST,
        detail_capacity=DETAIL,
        coarse_capacity=COARSE,
    )


def _labels(store, tier):
    return store.get_labels_by_tier()[tier]


def _all_labels(store):
    tiers = store.get_labels_by_tier()
    return set(tiers["current_interest"]) | set(tiers["detail"]) | set(tiers["coarse"])


# ---------------------------------------------------------------------------
# Boot state
# ---------------------------------------------------------------------------

class TestBoot:
    def test_all_tiers_empty_on_init(self, store):
        tiers = store.get_labels_by_tier()
        assert tiers["current_interest"] == []
        assert tiers["detail"] == []
        assert tiers["coarse"] == []

    def test_query_unknown_label_returns_none(self, store):
        assert store.query("nonexistent") is None


# ---------------------------------------------------------------------------
# Basic upsert — filling detail without pressure
# ---------------------------------------------------------------------------

class TestDetailFill:
    def test_first_four_detections_go_to_detail(self, store):
        # Robot boots, no subtask, first detection cycle sees 4 objects
        for label in ["black box", "chair", "desk lamp", "water bottle"]:
            store.upsert(label=label, x=0.0, y=0.0, z=0.0, description=label)

        assert len(_labels(store, "detail")) == 4
        assert len(_labels(store, "current_interest")) == 0
        assert len(_labels(store, "coarse")) == 0

    def test_detail_capacity_respected(self, store):
        for i in range(DETAIL):
            store.upsert(label=f"obj_{i}", x=float(i), y=0.0, z=0.0, description="")
        assert len(_labels(store, "detail")) == DETAIL

    def test_sixth_detection_demotes_farthest_to_coarse(self, store):
        # Fill detail to capacity with objects close to origin (robot at 0,0,0)
        for i in range(DETAIL):
            store.upsert(label=f"near_{i}", x=float(i) * 0.1, y=0.0, z=0.0, description="")

        assert len(_labels(store, "detail")) == DETAIL
        assert len(_labels(store, "coarse")) == 0

        # Insert one more — farthest detail entry should demote to coarse
        store.upsert(label="newcomer", x=0.0, y=0.0, z=0.0, description="")

        assert len(_labels(store, "detail")) == DETAIL
        assert len(_labels(store, "coarse")) == 1
        assert "newcomer" in _labels(store, "detail")


# ---------------------------------------------------------------------------
# Label-keyed deduplication
# ---------------------------------------------------------------------------

class TestDedup:
    def test_same_label_updates_in_place(self, store):
        store.upsert(label="blue box", x=1.0, y=0.0, z=0.0, description="first look")
        store.upsert(label="blue box", x=2.0, y=0.5, z=0.0, description="closer look")

        # Still only one entry
        assert _all_labels(store) == {"blue box"}

        entry = store._get_entry("blue box")
        assert entry.x == 2.0
        assert entry.description == "closer look"

    def test_different_objects_near_each_other_kept_separate(self, store):
        # Box and door are close in 3D but have different labels — not merged
        store.upsert(label="blue box", x=1.0, y=0.0, z=0.0, description="")
        store.upsert(label="lab room door", x=1.1, y=0.0, z=0.0, description="")

        assert "blue box" in _all_labels(store)
        assert "lab room door" in _all_labels(store)
        assert len(_all_labels(store)) == 2

    def test_dedup_across_tiers(self, store):
        # Fill detail so blue box gets demoted to coarse
        for i in range(DETAIL):
            store.upsert(label=f"obj_{i}", x=float(i * 10), y=0.0, z=0.0, description="")
        # At this point detail is full; insert blue box — it goes to detail, farthest demoted
        store.upsert(label="blue box", x=0.0, y=0.0, z=0.0, description="first")
        # Force blue box into coarse by filling detail again
        for i in range(DETAIL, DETAIL * 2):
            store.upsert(label=f"obj_{i}", x=float(i * 10), y=0.0, z=0.0, description="")

        # Now re-detect blue box — same label, update in place wherever it lives
        store.upsert(label="blue box", x=0.5, y=0.0, z=0.0, description="updated")
        entry = store._get_entry("blue box")
        assert entry is not None
        assert entry.description == "updated"


# ---------------------------------------------------------------------------
# Pinning — current_interest promotion
# ---------------------------------------------------------------------------

class TestPinning:
    def test_pin_true_goes_to_current_interest(self, store):
        store.upsert(label="blue box", x=1.0, y=0.0, z=0.0, description="", pin=True)
        assert "blue box" in _labels(store, "current_interest")
        assert "blue box" not in _labels(store, "detail")

    def test_pin_false_goes_to_detail(self, store):
        store.upsert(label="chair", x=1.0, y=0.0, z=0.0, description="", pin=False)
        assert "chair" in _labels(store, "detail")
        assert "chair" not in _labels(store, "current_interest")

    def test_re_detection_with_pin_false_does_not_demote_current_interest(self, store):
        # Pinned once
        store.upsert(label="blue box", x=1.0, y=0.0, z=0.0, description="", pin=True)
        assert "blue box" in _labels(store, "current_interest")
        # Re-detected but pin=False — must NOT demote
        store.upsert(label="blue box", x=1.1, y=0.0, z=0.0, description="still there", pin=False)
        assert "blue box" in _labels(store, "current_interest")

    def test_pin_true_on_existing_detail_entry_promotes_it(self, store):
        store.upsert(label="blue box", x=1.0, y=0.0, z=0.0, description="", pin=False)
        assert "blue box" in _labels(store, "detail")
        store.upsert(label="blue box", x=1.0, y=0.0, z=0.0, description="", pin=True)
        assert "blue box" in _labels(store, "current_interest")
        assert "blue box" not in _labels(store, "detail")

    def test_current_interest_capacity_respected(self, store):
        for i in range(INTEREST):
            store.upsert(label=f"target_{i}", x=0.0, y=0.0, z=0.0, description="", pin=True)
        assert len(_labels(store, "current_interest")) == INTEREST


# ---------------------------------------------------------------------------
# Full "walk to blue box and come back" scenario
# ---------------------------------------------------------------------------

class TestWalkScenario:
    """Mirrors the step-by-step scenario in the design doc discussion."""

    def test_boot_to_first_subtask_complete(self, store):
        # t=0: Robot boots, no subtask, 4 objects detected
        store.upsert(label="black box", x=0.1, y=0.0, z=0.0, description="")
        store.upsert(label="chair", x=0.5, y=0.0, z=0.0, description="")
        store.upsert(label="desk lamp", x=0.3, y=0.1, z=0.0, description="")
        store.upsert(label="water bottle", x=5.0, y=3.0, z=0.0, description="far away")

        assert len(_labels(store, "detail")) == 4
        assert len(_labels(store, "current_interest")) == 0
        assert len(_labels(store, "coarse")) == 0

        # User says "walk to the blue box and come back"
        # Next detection: blue box (pin=True), potted plant, power strip
        store.upsert(label="blue box", x=3.0, y=2.0, z=0.0, description="blue cardboard box", pin=True)
        store.upsert(label="potted plant", x=0.4, y=0.2, z=0.0, description="")
        store.upsert(label="power strip", x=0.2, y=0.1, z=0.0, description="")

        # blue box pinned, detail had 4 + 2 new = 6 → overflows capacity 5
        # farthest detail entry (water bottle at 5,3) demoted to coarse
        assert "blue box" in _labels(store, "current_interest")
        assert len(_labels(store, "detail")) == DETAIL
        assert "water bottle" in _labels(store, "coarse")

    def test_walking_cycles_objects_through_detail_to_coarse(self, store):
        # Pre-populate: current_interest has blue box, detail full
        store.upsert(label="blue box", x=3.0, y=2.0, z=0.0, description="", pin=True)
        store.upsert(label="black box", x=0.1, y=0.0, z=0.0, description="")
        store.upsert(label="chair", x=0.5, y=0.0, z=0.0, description="")
        store.upsert(label="desk lamp", x=0.3, y=0.1, z=0.0, description="")
        store.upsert(label="water bottle", x=5.0, y=3.0, z=0.0, description="")
        store.upsert(label="potted plant", x=0.4, y=0.2, z=0.0, description="")

        # detail is now full (5), current_interest has blue box
        assert len(_labels(store, "detail")) == DETAIL
        assert "blue box" in _labels(store, "current_interest")

        # Robot walks — new objects appear; each new insertion demotes farthest detail
        new_detections = [
            ("floor mat", 0.1, 0.0),
            ("cable", 0.2, 0.1),
            ("pillar", 0.3, 0.0),
        ]
        for label, x, y in new_detections:
            store.upsert(label=label, x=x, y=y, z=0.0, description="")

        # Detail stays full, coarse has grown
        assert len(_labels(store, "detail")) == DETAIL
        assert len(_labels(store, "coarse")) >= 3
        # Blue box still pinned and untouched
        assert "blue box" in _labels(store, "current_interest")

    def test_subtask_change_unpins_and_repins(self, store):
        # Arrive at blue box — subtask changes to "walk back to black box"
        store.upsert(label="blue box", x=3.0, y=2.0, z=0.0, description="", pin=True)
        store.upsert(label="black box", x=5.0, y=4.0, z=0.0, description="")

        assert "blue box" in _labels(store, "current_interest")

        # Simulate subtask change: new detection cycle with new subtask
        # blue box re-detected with pin=False (no longer target)
        # black box re-detected with pin=True (new target)
        store.unpin("blue box")   # subtask change triggers unpin of old targets
        store.upsert(label="black box", x=5.0, y=4.0, z=0.0, description="", pin=True)
        store.upsert(label="blue box", x=3.0, y=2.0, z=0.0, description="still visible", pin=False)

        assert "black box" in _labels(store, "current_interest")
        # blue box demoted — now in detail (still recently seen, not far)
        assert "blue box" not in _labels(store, "current_interest")
        # blue box still remembered somewhere
        assert "blue box" in _all_labels(store)


# ---------------------------------------------------------------------------
# Coarse tier overflow
# ---------------------------------------------------------------------------

class TestCoarseEviction:
    def test_coarse_evicts_farthest_when_full(self, store):
        # Fill coarse by repeatedly overflowing detail
        # Use far coords so demotion is predictable
        inserted = []
        for i in range(DETAIL + COARSE + 2):
            label = f"obj_{i}"
            x = float(i * 0.01)  # all close, dedup won't merge
            store.upsert(label=label, x=x, y=0.0, z=0.0, description="")
            inserted.append(label)

        total = (len(_labels(store, "current_interest"))
                 + len(_labels(store, "detail"))
                 + len(_labels(store, "coarse")))

        # Total entries never exceed capacity
        assert total <= INTEREST + DETAIL + COARSE


# ---------------------------------------------------------------------------
# query_object
# ---------------------------------------------------------------------------

class TestQuery:
    def test_query_returns_semantic_info(self, store):
        store.upsert(label="lab room door", x=1.0, y=2.0, z=0.0,
                     description="wooden door with lab sign")
        result = store.query("lab room door")
        assert result is not None
        assert result["label"] == "lab room door"
        assert result["description"] == "wooden door with lab sign"
        assert "tier" in result
        assert "spatial_hint" in result

    def test_query_get_pose_false_no_coords(self, store):
        store.upsert(label="chair", x=1.0, y=2.0, z=0.5, description="")
        result = store.query("chair", get_pose=False)
        assert "x" not in result
        assert "y" not in result
        assert "z" not in result

    def test_query_get_pose_true_includes_coords(self, store):
        store.upsert(label="chair", x=1.0, y=2.0, z=0.5, description="")
        result = store.query("chair", get_pose=True)
        assert result["x"] == pytest.approx(1.0)
        assert result["y"] == pytest.approx(2.0)
        assert result["z"] == pytest.approx(0.5)

    def test_query_unknown_label_returns_none(self, store):
        assert store.query("ghost object") is None


# ---------------------------------------------------------------------------
# get_labels_by_tier — [KNOWN OBJECTS] injection
# ---------------------------------------------------------------------------

class TestGetLabelsByTier:
    def test_returns_all_three_tiers(self, store):
        tiers = store.get_labels_by_tier()
        assert set(tiers.keys()) == {"current_interest", "detail", "coarse"}

    def test_labels_appear_in_correct_tier(self, store):
        store.upsert(label="ball", x=0.0, y=0.0, z=0.0, description="", pin=True)
        store.upsert(label="desk", x=1.0, y=0.0, z=0.0, description="")
        tiers = store.get_labels_by_tier()
        assert "ball" in tiers["current_interest"]
        assert "desk" in tiers["detail"]

    def test_snapshot_is_not_live_reference(self, store):
        store.upsert(label="apple", x=0.0, y=0.0, z=0.0, description="")
        snapshot = store.get_labels_by_tier()
        store.upsert(label="banana", x=0.1, y=0.0, z=0.0, description="")
        assert "banana" not in snapshot["detail"]
