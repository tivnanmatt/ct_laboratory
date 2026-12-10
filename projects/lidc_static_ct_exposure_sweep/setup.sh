#!/bin/bash
# One-time per machine (already done on axis03):   HF_HUB_OFFLINE=0 bash run_container.sh bash setup.sh
# Extra Python packages for the two observers that are not in the image, and the text encoder CT-CLIP needs.
# The packages go into /cache/deps/<observer> and are put on the path only by the module that needs them
# (ct_laboratory.pipeline.observers), so the image is not changed and the versions CT-CLIP needs (transformers 4.x) are not disturbed.
set -e
pip install --no-deps --target /cache/deps/monaidet pytorch-ignite==0.5.5
pip install --no-deps --target /cache/deps/nvreason transformers==5.6.2 huggingface_hub==1.33.0 hf_xet==1.8.0 tokenizers==0.22.2 \
    flash-linear-attention==0.6.1 fla-core==0.6.1 timm==1.0.22 dynamic-network-architectures==0.4.3 \
    typer==0.29.1 rich==15.0.0 shellingham==1.5.4 markdown-it-py==4.2.0 mdurl==0.1.2 docstring_parser==0.18.0 httpx httpcore h11 anyio sniffio click annotated-doc
python -c "from transformers import BertTokenizer, BertModel; n='microsoft/BiomedVLP-CXR-BERT-specialized'; BertTokenizer.from_pretrained(n, do_lower_case=True); BertModel.from_pretrained(n)"
