# Three.js from prompt photos

One photo in, one Three.js module out. gpt-6.3-astra writes a first draft and edits it; gpt-6.2-sol reads the printed text on the photo and
repairs a module that the validator rejects. Every step that changes the module looks at renders of it next to the photo.

Entry point: `main.py` -> `async generate(image, seed, witness) -> str | None`. The chain is `Line.built` in `miner404/pipeline.py`.

1. **Text.** Visible words and numbers are read once from the photo, letter by letter, and given to every later request.
2. **Draft** at high effort. If it cannot be used even after one repair, gpt-6.2-sol writes the draft instead.
3. **First edit** at high effort: the two or three differences a viewer would notice first, the largest surfaces before the details.
4. **Rounds** for as long as the credits allow (`Line.rounds`, usually one to three). In each round
   - gpt-6.3-astra gets one small picture, the photo beside the module's best view and six views from other sides, and names what a viewer
     would find wrong at that size, the most visible first, and what is already right and must stay (`miner404/critic.py`);
   - the next edit, at medium effort, fixes those points without smoothing away the detail that was good. It sees the photo and the module
     side by side from the photo's own camera, whole and in two enlarged halves, and the module from six sides;
   - the new version and the old one are put next to the photo and gpt-6.3-astra is asked which is the better copy, once in each order. If it
     cannot tell, it is asked again with larger pictures and another question. The new version stays unless the old one is preferred.

**The photo's camera** is found by `miner404/sight.py`: renders of the module from many directions are compared with the photo by the direction
of their edges, by colour and by outline (NumPy and Pillow, no trained model). It is used to draw the module at the same place and scale as the
photo in the pictures above. The module itself is not turned to match it: it stands upright, and only a low object is pitched 15 or 30 degrees
toward the front by the wrapper, as in the code this miner is based on.

**The judge's camera.** The critic and the comparison of two versions see the module from the camera the platform will fit for judging. The
fit repeats the platform's published `fit-camera.cpp`: a helper module (`miner404/camera.js`) works it out from the finished geometry and
shows the four numbers as black and white squares.

To do that the helper needs what the platform's fit compares the model with, so it is given a small table made from the photo. The photo is
padded to a square and reduced to 96 x 96, the square around the object is divided into 36 x 36 cells, and for each cell the table holds the
mean colour of the object in it and the share of the cell the object covers (`goal` in `miner404/sight.py`, the same steps as `readReference`
in the platform's code). The table is used only to choose the camera for our own pictures. Neither the helper nor the table is ever part of
the submitted module, which is only the code written by the two models and the wrapper. If the helper's picture is refused or cannot be read,
the photo's camera is used and the chain goes on.

**Edits** name the lines they replace by number and a short check code (`miner404/lineedit.py`). If the validator rejects the edited module,
the edits it points at are left out one at a time until the module passes. An edit that would make the module too slow, or that stretches the
whole object along one axis, is not taken.

**What this miner does not do.** No learned weights, no meshes or textures from outside, no pixels of the photo in the submitted module, no
stored answers for known photos. No request asks for painted highlights or shadows.

The wording of the critic and of the comparison is ours. It was tuned on photos of earlier rounds with a local copy of the published judge of
the `codex/astra-high-judge` branch, and it asks for the same things that judge looks at. The texts of the draft and of the first edit still
describe the cameras of the previous judge: they come from the code this miner is based on, and changing them made the drafts worse.

## Live run

```sh
uv venv --python 3.13 .venv-live
uv pip install --python .venv-live/bin/python -r requirements.txt
git clone --branch miner-runtime-v0.1.5 --depth 1 https://github.com/404-Repo/404-gen-subnet.git ../404-sdk
```

Create `witness.json` next to `main.py`, with `witness_url` set to `https://witness.subnet404.xyz` and
`proof_parameters` set to the absolute path of `404-sdk/witness-server/verifier/params`. Then:

```sh
.venv-live/bin/python main.py --prompts prompts.txt --seed PUBLISHED_SEED --wallet-name NAME --wallet-hotkey HOTKEY
```

## Credits

The base of this miner is shakespeare1630/whimbrel-skerry @ ff66966 (round 14, MIT License): the requests of the draft and of the first edit,
the edit format, the wrapper and the guards around the module. The rounds, the critic, the comparison of two versions, the search for the
photo's camera and the repair of rejected edits are by bujhmml.

whimbrel-skerry itself builds on Olauge-Secret/gadwall-tarn-wick @ 88d49dd (round 12); its edits by line number follow ideas published in
Olauge-Secret/knot-gill-scar (round 13), and parts of the request text for them are adapted from there. The settings of the late edits follow
bottleneck-earbud/sanderling-tarn-wick (round 13).

## Third-party code

`miner404/patch.py` and the SEARCH/REPLACE edit format are MIT-licensed third-party code (see `NOTICE.md`).
