import subprocess

import kaggle_train


def test_wait_repushes_when_cancellation_cannot_be_verified(monkeypatch, capsys):
    statuses = iter(["QUEUED"] * 4 + ["RUNNING"])

    monkeypatch.setattr(kaggle_train.time, "sleep", lambda _: None)
    monkeypatch.setattr(kaggle_train, "get_kernel_status", lambda _: next(statuses))
    monkeypatch.setattr(kaggle_train, "cancel_current_kernel_session", lambda *_: False)

    push_calls = []

    def push_kernel(_env):
        push_calls.append(True)
        return subprocess.CompletedProcess(
            args=["kaggle", "kernels", "push"],
            returncode=0,
            stdout="Kernel successfully pushed.",
            stderr="",
        )

    monkeypatch.setattr(kaggle_train, "push_kernel", push_kernel)

    status = kaggle_train.wait_for_kernel_scheduling(
        {},
        max_repushes=1,
        push_output="Initial push.",
    )

    assert status == "RUNNING"
    assert len(push_calls) == 1
    assert "re-pushing the kernel anyway" in capsys.readouterr().out
