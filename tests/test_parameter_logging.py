import torch

from instanseg.instanseg_model import InstanSegModel


class RecordingLogger:
    def __init__(self):
        self.messages = []

    def info(self, message):
        self.messages.append(message)


def test_model_parameter_counts_are_logged():
    model = InstanSegModel.__new__(InstanSegModel)
    model.model = torch.nn.Sequential(
        torch.nn.Linear(2, 2),
        torch.nn.Linear(2, 1),
    )
    model.model[0].weight.requires_grad_(False)
    model.model[0].bias.requires_grad_(False)

    logger = RecordingLogger()
    model._log_model_parameter_counts(logger)

    assert logger.messages == [
        "Model parameter counts - "
        "Frozen parameters: 6 | "
        "Learnable parameters: 3 | "
        "Total parameters: 9"
    ]
