"""
Tests for nanochat/execution.py sandboxed execution.

python -m pytest tests/test_execution.py -v
"""

import io

from nanochat.execution import (
    ExecutionResult,
    WriteOnlyStringIO,
    capture_io,
    chdir,
    execute_code,
)


# --------------------------------------------------------------------------- #
# ExecutionResult
# --------------------------------------------------------------------------- #

class TestExecutionResult:

    def test_success_repr(self):
        r = ExecutionResult(success=True, stdout="hi\n", stderr="")
        text = repr(r)
        assert "success=True" in text
        assert "hi" in text

    def test_timeout_repr(self):
        r = ExecutionResult(success=False, stdout="", stderr="", timeout=True, error="Timed out")
        text = repr(r)
        assert "timeout=True" in text
        assert "Timed out" in text

    def test_memory_repr(self):
        r = ExecutionResult(success=False, stdout="", stderr="", memory_exceeded=True, error="OOM")
        text = repr(r)
        assert "memory_exceeded=True" in text

    def test_defaults(self):
        r = ExecutionResult(success=True, stdout="", stderr="")
        assert r.error is None
        assert r.timeout is False
        assert r.memory_exceeded is False


# --------------------------------------------------------------------------- #
# WriteOnlyStringIO
# --------------------------------------------------------------------------- #

class TestWriteOnlyStringIO:

    def test_write_ok(self):
        s = WriteOnlyStringIO()
        s.write("hello")
        # getValue still works (inherited from StringIO)
        assert s.getvalue() == "hello"

    def test_read_raises(self):
        s = WriteOnlyStringIO()
        try:
            s.read()
            assert False, "Expected IOError"
        except IOError:
            pass

    def test_readline_raises(self):
        s = WriteOnlyStringIO()
        try:
            s.readline()
            assert False, "Expected IOError"
        except IOError:
            pass

    def test_readlines_raises(self):
        s = WriteOnlyStringIO()
        try:
            s.readlines()
            assert False, "Expected IOError"
        except IOError:
            pass

    def test_not_readable(self):
        s = WriteOnlyStringIO()
        assert s.readable() is False


# --------------------------------------------------------------------------- #
# chdir context manager
# --------------------------------------------------------------------------- #

class TestChdir:

    def test_chdir_dot_noop(self):
        import os
        cwd = os.getcwd()
        with chdir("."):
            assert os.getcwd() == cwd
        assert os.getcwd() == cwd

    def test_chdir_tmp(self, tmp_path):
        import os
        cwd = os.getcwd()
        target = str(tmp_path)
        with chdir(target):
            assert os.getcwd() == target
        assert os.getcwd() == cwd


# --------------------------------------------------------------------------- #
# capture_io
# --------------------------------------------------------------------------- #

class TestCaptureIO:

    def test_stdout_captured(self):
        with capture_io() as (stdout, stderr):
            print("captured text")
        assert "captured text" in stdout.getvalue()
        assert stderr.getvalue() == ""

    def test_stderr_captured(self):
        import sys
        with capture_io() as (stdout, stderr):
            print("error text", file=sys.stderr)
        assert "error text" in stderr.getvalue()

    def test_stdin_blocked(self):
        with capture_io() as (stdout, stderr):
            import sys
            assert sys.stdin.readable() is False


# --------------------------------------------------------------------------- #
# execute_code (integration)
# --------------------------------------------------------------------------- #

class TestExecuteCode:

    def test_simple_print(self):
        result = execute_code("print('hello world')")
        assert result.success is True
        assert "hello world" in result.stdout
        assert result.timeout is False

    def test_arithmetic(self):
        result = execute_code("x = 2 + 3\nprint(x)")
        assert result.success is True
        assert "5" in result.stdout

    def test_syntax_error(self):
        result = execute_code("def foo(")
        assert result.success is False
        assert result.error is not None
        assert "SyntaxError" in result.error

    def test_runtime_error(self):
        result = execute_code("1 / 0")
        assert result.success is False
        assert "ZeroDivisionError" in result.error

    def test_name_error(self):
        result = execute_code("print(undefined_variable)")
        assert result.success is False
        assert "NameError" in result.error

    def test_timeout(self):
        result = execute_code("import time; time.sleep(10)", timeout=1.0)
        assert result.success is False
        assert result.timeout is True

    def test_empty_code(self):
        result = execute_code("")
        assert result.success is True
        assert result.stdout == ""

    def test_multiline(self):
        code = """
results = []
for i in range(5):
    results.append(i * i)
print(results)
"""
        result = execute_code(code)
        assert result.success is True
        assert "[0, 1, 4, 9, 16]" in result.stdout

    def test_import_math(self):
        result = execute_code("import math; print(math.pi)")
        assert result.success is True
        assert "3.14" in result.stdout

    def test_stderr_captured(self):
        code = "import sys; print('warn', file=sys.stderr)"
        result = execute_code(code)
        assert result.success is True
        assert "warn" in result.stderr
