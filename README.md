# MGI-Net

**Mask-Guided Inpainting Network for Fetal Ultrasound Annotation
Removal**

This repository provides the PyTorch implementation of **MGI-Net**, an
end-to-end framework for removing artificial annotations (text, markers,
calipers) from fetal ultrasound images.

The network consists of: - Encoder with Modified Partial Convolution
(MPConv) - Bottleneck block: FFN → SGCA → FFN - Decoder with mask
propagation - Spatial-Guided Channel Attention (SGCA)

The method is designed to improve robustness across imaging planes and
ultrasound devices and to enhance downstream medical image analysis
tasks.

------------------------------------------------------------------------

## Project Structure

    MGI-Net/
    ├── src/          # Network modules
    ├── train.py      # Training script
    └── README.md

------------------------------------------------------------------------

