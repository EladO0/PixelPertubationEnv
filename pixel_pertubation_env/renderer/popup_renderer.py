import matplotlib.pyplot as plt
from .labels import cifar10_labels


def render(source, target, source_prediction, source_certainty, prediction, certainty):
    color = "crimson" if source_prediction != prediction else "black"
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(source)
    axes[0].set_title(
        f"source: {cifar10_labels[source_prediction]}({100*source_certainty:.2f}%)")
    axes[0].axis('off')

    axes[1].imshow(target)
    axes[1].set_title(
        f"output {cifar10_labels[prediction]}({100*certainty:.2f}%)", color=color)
    axes[1].axis('off')

    plt.tight_layout()
    plt.show()
