# DF-MVR reproduction status

## Method

DF-MVR (Deep Fusion Multi-View Reconstruction) is a weakly supervised
three-view face reconstruction model. It uses three shared-weight image
encoders, face-mask-guided feature fusion and a BFM09 parametric decoder. The
official repository is cloned under the ignored path
`research/external/DF_MVR`.

## Assets obtained

The official repository links were followed and the released checkpoints were
downloaded locally:

| Asset | Size | Status |
|---|---:|---|
| `pretrain/face_mask.pth` | 53,303,491 bytes | downloaded |
| `pretrain/000000279.pth` | 442,691,305 bytes | downloaded |

SHA-256 checksums from the downloaded files are
`4f38a5e57fe7517a88b5cbd398f43d1efafc3bb900fbb1ab2dee89ac1845e7e2`
(mask) and
`0994c28b75965bd02baa4ae7f11d053a1cbfcffec124606d819ebf64e474397`
(reconstruction checkpoint).

These files are intentionally ignored by Git and are not copied into the
research results or published artifacts.

## Reproduction blocker

The first exact invocation also exposed platform-specific dependencies. The
repository imports `h5py` (installed successfully), then imports `SharedArray`.
`SharedArray` has no compatible Windows wheel here and its source build fails
because it includes POSIX-only `sys/mman.h`. That dependency is used by the
original Pixel-Face data-loader shared-memory cache. Even after bypassing that
loader, the network constructor still requires the licensed BFM file below.

The official model constructor instantiates `Face3D`, which requires
`lib/BFM/model_basis/BFM2009/BFM_model_front.mat`. The repository does not
ship that file; the README instructs the user to obtain the Basel Face Model
separately. The model also expects the private Pixel-Face dataset layout and
its three-view preprocessing. Neither the licensed BFM file nor the complete
Pixel-Face release is present in this worktree.

The Basel Face Model is access-controlled and licensed for non-commercial
research. I did not silently download or substitute an unverified mirror. The
official DF-MVR checkpoints therefore establish that the method is available,
but do not constitute an executed benchmark on AST-Face or RealDenseFace.

## Why this is not reported as a result

Running the network with a different BFM topology, replacing its preprocessing,
or evaluating only rendered sample images would not be a faithful reproduction
and would make its ratio error incomparable with UVFaceFusion, VGGTFace and the
endpoint-correction method. The correct next step is to obtain the licensed
BFM09 asset and Pixel-Face access, then run the original three-view inference
unchanged before adapting its output to the five-photo ratio protocol.

The source implementation and checkpoint links are recorded in the official
[DF-MVR repository](https://github.com/weiguangzhao/DF_MVR). The BFM licensing
requirements are described by the [Basel Face Model download page](https://www.faces.dmi.unibas.ch/bfm/index.php?id=downloads&nav=1-2).
