# Demo faces

Both images are AI-generated (StyleGAN). The people shown do not exist.

| File | Source | Licence on Wikimedia Commons |
| --- | --- | --- |
| demo-face-2.jpg (default demo) | https://commons.wikimedia.org/wiki/File:Woman_1.jpg (StyleGAN, 2019) | Public domain (PD-algorithm: no human authorship) |
| demo-face-1.jpg (spare; smiling with teeth, so not used by default) | https://commons.wikimedia.org/wiki/File:This_Person_Does_Not_Exist_example.jpg (StyleGAN2, thispersondoesnotexist.com) | Public domain (PD-algorithm) |

Caveat noted on Commons: the UK and Hong Kong give computer-generated works 50 years of copyright. Fine for an internal proof of concept; have legal confirm, or use a licensed synthetic face, before any public or commercial use.

## Models

- `public/models/hair_segmenter.tflite`: MediaPipe HairSegmenter, Apache-2.0. Source: https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Hair
- `public/models/selfie_multiclass_256x256.tflite`: MediaPipe multi-class selfie segmenter (hair, body skin, face skin, clothes, accessories), Apache-2.0. Source: https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite
