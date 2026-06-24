"""
Tests for tasks/common.py (Task, TaskMixture, TaskSequence, render_mc).

python -m pytest tests/test_tasks_common.py -v
"""

from tasks.common import Task, TaskMixture, TaskSequence, render_mc


# --------------------------------------------------------------------------- #
# Concrete Task subclass for testing
# --------------------------------------------------------------------------- #

class DummyTask(Task):
    """Minimal concrete subclass for testing base Task logic."""

    def __init__(self, data, **kwargs):
        super().__init__(**kwargs)
        self._data = data

    @property
    def eval_type(self):
        return "categorical"

    def num_examples(self):
        return len(self._data)

    def get_example(self, index):
        return self._data[index]


# --------------------------------------------------------------------------- #
# Task (base class)
# --------------------------------------------------------------------------- #

class TestTask:

    def test_len_full(self):
        t = DummyTask(list(range(10)))
        assert len(t) == 10

    def test_len_with_stop(self):
        t = DummyTask(list(range(10)), start=2, stop=7)
        assert len(t) == 5

    def test_len_with_step(self):
        t = DummyTask(list(range(10)), start=0, stop=10, step=3)
        # indices: 0, 3, 6, 9 -> 4 items
        assert len(t) == 4

    def test_getitem_start_offset(self):
        t = DummyTask(list(range(10)), start=5)
        assert t[0] == 5
        assert t[1] == 6

    def test_getitem_with_step(self):
        t = DummyTask(list(range(20)), start=0, step=2)
        assert t[0] == 0
        assert t[1] == 2
        assert t[2] == 4

    def test_getitem_with_start_and_step(self):
        t = DummyTask(list(range(20)), start=3, step=5)
        assert t[0] == 3
        assert t[1] == 8
        assert t[2] == 13

    def test_eval_type(self):
        t = DummyTask([])
        assert t.eval_type == "categorical"

    def test_invalid_start_raises(self):
        try:
            DummyTask([], start=-1)
            assert False, "Expected AssertionError"
        except AssertionError:
            pass

    def test_invalid_step_raises(self):
        try:
            DummyTask([], step=0)
            assert False, "Expected AssertionError"
        except AssertionError:
            pass

    def test_stop_less_than_start_raises(self):
        try:
            DummyTask([], start=5, stop=3)
            assert False, "Expected AssertionError"
        except AssertionError:
            pass

    def test_empty_range(self):
        t = DummyTask(list(range(10)), start=5, stop=5)
        assert len(t) == 0


# --------------------------------------------------------------------------- #
# TaskMixture
# --------------------------------------------------------------------------- #

class TestTaskMixture:

    def test_total_length(self):
        t1 = DummyTask(["a", "b", "c"])
        t2 = DummyTask(["x", "y"])
        mix = TaskMixture([t1, t2])
        assert len(mix) == 5

    def test_all_examples_accessible(self):
        t1 = DummyTask([10, 20])
        t2 = DummyTask([30, 40, 50])
        mix = TaskMixture([t1, t2])
        results = [mix[i] for i in range(len(mix))]
        assert sorted(results) == [10, 20, 30, 40, 50]

    def test_deterministic_shuffle(self):
        t1 = DummyTask(list(range(10)))
        t2 = DummyTask(list(range(100, 110)))
        mix1 = TaskMixture([t1, t2])
        mix2 = TaskMixture([t1, t2])
        r1 = [mix1[i] for i in range(len(mix1))]
        r2 = [mix2[i] for i in range(len(mix2))]
        assert r1 == r2

    def test_oversampling(self):
        t1 = DummyTask(["a", "b"])
        mix = TaskMixture([t1, t1])
        assert len(mix) == 4

    def test_single_task(self):
        t = DummyTask([1, 2, 3])
        mix = TaskMixture([t])
        assert len(mix) == 3
        results = sorted([mix[i] for i in range(3)])
        assert results == [1, 2, 3]


# --------------------------------------------------------------------------- #
# TaskSequence
# --------------------------------------------------------------------------- #

class TestTaskSequence:

    def test_total_length(self):
        t1 = DummyTask(["a", "b"])
        t2 = DummyTask(["c", "d", "e"])
        seq = TaskSequence([t1, t2])
        assert len(seq) == 5

    def test_sequential_access(self):
        t1 = DummyTask([10, 20])
        t2 = DummyTask([30, 40])
        seq = TaskSequence([t1, t2])
        assert seq[0] == 10
        assert seq[1] == 20
        assert seq[2] == 30
        assert seq[3] == 40

    def test_single_task(self):
        t = DummyTask([1, 2, 3])
        seq = TaskSequence([t])
        assert len(seq) == 3
        assert seq[0] == 1
        assert seq[2] == 3


# --------------------------------------------------------------------------- #
# render_mc
# --------------------------------------------------------------------------- #

class TestRenderMC:

    def test_basic_rendering(self):
        result = render_mc(
            "What is 2+2?",
            letters=["A", "B", "C", "D"],
            choices=["3", "4", "5", "6"],
        )
        assert "Multiple Choice question: What is 2+2?" in result
        assert "3=A" in result
        assert "4=B" in result
        assert "5=C" in result
        assert "6=D" in result
        assert "Respond only with the letter" in result

    def test_two_choices(self):
        result = render_mc("Is the sky blue?", ["A", "B"], ["Yes", "No"])
        assert "Yes=A" in result
        assert "No=B" in result

    def test_choice_before_letter(self):
        result = render_mc("Q?", ["A"], ["Answer"])
        assert "- Answer=A\n" in result
