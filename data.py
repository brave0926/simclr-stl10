import torch
from torchvision import datasets, transforms

# STL-10 per-channel mean / std (commonly used values for STL-10)
MEAN = (0.4467, 0.4398, 0.4066)
STD = (0.2603, 0.2566, 0.2713)


class TwoViews:
    """Apply the same random augmentation pipeline twice -> two different views of one image."""

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, img):
        return self.transform(img), self.transform(img)


def simclr_transform(size=96):
    # SimCLR augmentations (paper, Appendix A): crop + flip + colour distortion + blur
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.08, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0))], p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def plain_transform():
    # no augmentation: for linear evaluation and for all test images
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def supervised_transform(size=96):
    # standard augmentation for the supervised baseline
    return transforms.Compose([
        transforms.RandomCrop(size, padding=12),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def get_pretrain_loader(batch_size=256, num_workers=8, root="./data"):
    """100,000 unlabeled images, each returned as two augmented views (labels are -1)."""
    ds = datasets.STL10(root, split="unlabeled", download=True, transform=TwoViews(simclr_transform()))
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                                       pin_memory=True, drop_last=True, persistent_workers=num_workers > 0)


def get_labeled_loaders(train_transform, batch_size=256, num_workers=8, root="./data"):
    """5,000 labeled train images (with the given transform) and 8,000 test images (no augmentation)."""
    train = datasets.STL10(root, split="train", download=True, transform=train_transform)
    test = datasets.STL10(root, split="test", download=True, transform=plain_transform())
    train_loader = torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True,
                                               num_workers=num_workers, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(test, batch_size=512, shuffle=False,
                                              num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader


if __name__ == "__main__":
    pre = get_pretrain_loader(batch_size=8, num_workers=0)
    (v1, v2), y = next(iter(pre))
    print("unlabeled images:", len(pre.dataset), "| batches per epoch at 256:", len(pre.dataset) // 256)
    print("view 1:", tuple(v1.shape), "view 2:", tuple(v2.shape), "labels:", y.tolist())
    print("views differ:", not torch.allclose(v1, v2))
    tr, te = get_labeled_loaders(plain_transform(), batch_size=8, num_workers=0)
    x, y = next(iter(tr))
    print("labeled train:", len(tr.dataset), "| test:", len(te.dataset))
    print("batch:", tuple(x.shape), "labels:", y.tolist())
    print("classes:", tr.dataset.classes)
