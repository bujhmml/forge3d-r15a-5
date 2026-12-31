from __future__ import annotations

import re
from pathlib import Path

_RULES = re.sub(
    r"## Rendering context.*?(?=## Essential patterns)",
    "",
    Path(__file__).with_name("js_rules.md").read_text(encoding="utf-8"),
    flags=re.DOTALL,
).strip()

TARGET = "Reconstruct the object in this target image as the specified Three.js module."

_JUDGING_CHAIN = """## How the asset is judged

- Your module is wrapped automatically: the returned object is centered and uniformly scaled to fill the
  [-0.5, 0.5] cube. Build at any convenient natural scale; do not add your own fitting code.
- First stage, deciding most comparisons: a VLM judge compares four views by cameras on the +Z side with the target, on
  a white background in bright neutral light: 30 degrees left of +Z, 30 degrees right of +Z, straight on from slightly
  below, and straight on from 30 degrees above. Penalties: 3 = minor shape differences or missing small details,
  5 = wrong style or significant details missing, 7 = related but wrong object, 10 = wrong object.
- Second stage, deciding close comparisons: the judge rates a 2x2 grid of views around the object (front-right, back
  right, back left, front-left, from slightly above) on a mid-gray background in the same bright neutral light. It
  checks color and material accuracy, missing details, and a checklist of countable features, so every part must stay
  recognizable and keep its color there too.
- A missing, flat, hollow or paper-thin back or side loses. Stray floors, walls, backdrops, pedestals or boxes count as
  artifacts. Near-white thin geometry is checked against a gray background.

## Pose

Y is up and the object keeps its real orientation: it stands on its base as it does in reality. Turn it about the Y
axis so the side the photo shows faces +Z, with the same left-right direction. Keep a lean or diagonal only when the
object itself lies, leans or runs diagonally in the photo; never tilt or rotate the whole object to copy the photo's
camera angle, because the judge's cameras are fixed.
- A long object shown from the side (car, boat, train, shoe, knife, animal in profile) runs along X, not toward the
  camera.
- A thin flat object shown face-on (plate, tray, clock, sign, coin, book cover) turns that face toward +Z.
- An object whose height is under half its width or depth is tilted 15 degrees toward the cameras automatically, except
  a long thin one (narrow side under a quarter of its long side), which stays level. Do not add or correct that tilt.
- Scale only uniformly: set each part's proportions in its own geometry, never with a non-uniform scale on the whole
  object or on a group that holds the whole object."""

_GUIDANCE_CHAIN = """## How to build it

- Reconstruct only the main object; ignore background, ground, shadows and reflections.
- Match the silhouette and proportions first (estimate each part relative to the largest dimension), then
  reproduce counts of repeated features exactly (legs, spokes, ribs, buttons, numerals, windows...).
- Be thorough: a complete module is usually 6,000 to 8,000 tokens of code. Spend that on what the photo shows: every
  distinct part, accurate profiles, bevels, rims, seams, handles, holes, feet, and printed patterns or labels (a small
  DataTexture on the right face). Use helper functions and loops, so the length goes into detail and not repetition.
- Copy the details a viewer would name first: visible text and logos letter by letter, rows of stones, chain links,
  foot caps, zippers, mesh and weave, and the colors of parts seen through windows.
- Match colors from the image as hex values, keeping their hue and saturation; do not wash them out. Between two
  shades, take the deeper one in the bright light, but avoid near-black: use at least about #2a2a2a for black parts.
- Metals: metalness about 0.5-0.6, low roughness and a light base color (silver around #c0c0c0, gold around #d4a64a).
  Silver at metalness 1.0 is about a tenth darker than at 0.6.
- Glass and clear plastic: transparent: true with opacity 0.35-0.6, a visible tint and visible rims, so the object
  stays visible on a white background.
- Use smooth, well-tessellated forms for organic shapes (LatheGeometry profiles, scaled spheres, CapsuleGeometry,
  TubeGeometry along CatmullRomCurve3, ExtrudeGeometry with bevels) and crisp primitives for hard surfaces. Lathe and
  Shape points are THREE.Vector2; tube paths use THREE.Vector3.
- Openings (cups, bowls, pots, tubes) need real wall thickness: a lathe profile that walks up the outside, across the
  rim and back down the inside, or Shape holes for extrusions. A dark patch is not a hole.
- Thin parts (wires, rods, frames, straps) need a visible thickness of at least about 1% of the object's size.
- Wheels turn with their axle: on a vehicle shown from the side (axles along Z), tori keep their default orientation
  and cylinders need rotation.x = Math.PI / 2; on a vehicle facing +Z (axles along X), tori need
  rotation.y = Math.PI / 2 and cylinders rotation.z = Math.PI / 2.
- Slow scenes time out. Stay under about 60,000 vertices, 120 draw calls and 5,000 instances; share geometries and
  materials, use InstancedMesh for repeats, and keep each DataTexture at most 512x512. Per-pixel texture loops stay
  cheap: use at most 256x256 when each pixel does more than a few operations, no Math.exp or Math.pow and no nested
  blending loops per pixel, and precompute curves and noise into small tables. Geometry with a map needs UVs.
- Never put a unary minus or plus directly before ** (-x ** 2 is a syntax error); write -(x ** 2).
- Fully deterministic code only."""

GENERATE_CHAIN = "\n\n".join([
    "You are an expert procedural 3D modeler. Recreate the object in the target image as a complete, "
    "deterministic Three.js ES module. Return only the JavaScript module: no Markdown fences, no explanation.",
    _RULES,
    _JUDGING_CHAIN,
    _GUIDANCE_CHAIN,
])

_SLANT_ANCHOR = "- Scale only uniformly:"
_SLANT = ("- A long thin object that itself runs diagonally across the photo (a utensil, tool, rod, tube or handheld device)\n"
          "  keeps the slant the photo shows. Build it along X as above, then turn the whole object about the Z axis by the\n"
          "  angle its long axis makes with the horizontal in the photo, so the end that is higher in the photo is higher in\n"
          "  the model too, on the same side. Do not slant an object the photo shows level or upright.\n")
assert GENERATE_CHAIN.count(_SLANT_ANCHOR) == 1
GENERATE_CHAIN_SLANT = GENERATE_CHAIN.replace(_SLANT_ANCHOR, _SLANT + _SLANT_ANCHOR, 1)
assert GENERATE_CHAIN_SLANT != GENERATE_CHAIN

REWRITE = """Improve the current module so it matches the target more closely. Every visible difference costs points.
The images above are the target, then the current module close up from the judge's four front cameras in this order:
30 degrees left, 30 degrees right, from slightly below, from above. Each close-up shows the module at the judge's
resolution, so judge its fine detail from these. The last image is the judge's second-stage grid: bright neutral light on
gray, with views around the object.

Compare them with the target and fix what differs, in this order:
1. Pose: which side faces the cameras; upright, lying, leaning or diagonal; the same left-right direction. A wrong pose
   costs the most, so fix it first by turning the whole object in code.
2. Proportions: the overall width : height : depth, then the size and position of each part. Correct proportions in
   the parts' own sizes and positions, never by scaling the whole object or a group that holds it.
3. Signature details: what a viewer would name first about this object (exact text letter by letter, rows of stones,
   chain links, foot caps, seat colors, zippers, mesh, handles). Count every repeated part.
4. Colors and materials in the bright views: hue, saturation, depth of tone, gloss, transparency.
5. The grid: every part must stay recognizable and keep its color. Lighten or lower the metalness of any part that
   goes black there, and complete any back or side that is missing, flat or hollow.

Ignore differences caused only by the plain background or the lights. Keep everything that already matches; do not
simplify or drop correct detail. Make each change large enough to be visible in the renders.{focus}

Reply format for this step only: first the differences you found, most damaging first (at most 12 short bullets, no
code), then exactly one ```javascript fenced code block with the complete improved module, not a patch.

Current module:
{source}"""

PLAYBOOK = (
    "\n\nWhat matters most when the model is compared with the photo, as found on renders like these. Use it to choose "
    "what to fix now:\n"
    "- Biggest gain: put each key part where the photo has it and at the photo's angle. A part shifted by 3% of the "
    "object's size or tilted 10 degrees is already a clear loss, so move and turn parts boldly until they line up with "
    "the photo.\n"
    "- Next: give a key part its photo size when it is plainly off. 15% is visible, and too big is worse than too small.\n"
    "- Losses to avoid: a part the photo does not show (worse than leaving one out), deleting a part the photo has, a "
    "simplified pattern or print, a shifted hue, a washed-out color, a changed lightness, more shine or metal than the "
    "photo.\n"
    "- No effect: parts under about 2% of the object's size.")

REPAIR = """This module was rejected by the validator. Fix every reported error with minimal changes while keeping
its reconstruction of the target. Return the complete corrected module.

Validation errors:
{errors}

Rejected module:
{source}"""

VERTEX_REPAIR = """The validator rejected this module only because it has too many vertices: {count:,}, counted after
identical vertices were merged, and the limit is {limit:,}. Edit it so it has at most about {goal:,} vertices (about
{cut}% fewer) and looks the same in the renders:
- lower the segment counts of the densest parts first (radial, height, tubular, curve, path and extrusion segments of
  cylinders, spheres, tori, tubes, lathes and extrusions), only as far as their outlines stay smooth up close;
- merge or simplify parts that are hidden inside other parts or too small to see;
- keep every visible part with its shape, size, position, colors and materials, and keep all text and markings;
- do not scale the object or any part to do this.

Reply format for this step only: first the parts you lighten and how (at most 8 short bullets, no code), then edits to
the rejected module, not a new module, as one or more blocks:
<<<<<<< SEARCH
(lines copied exactly from the rejected module)
=======
(the lines that replace them)
>>>>>>> REPLACE
Copy the SEARCH lines character for character, with their indentation, and take enough of them that they occur only
once in the module. Blocks are applied one after another. An empty replacement deletes the lines.

Rejected module:
{source}"""


SPEED_REPAIR = """This module is too slow for the validator, which allows 5 seconds for module evaluation plus generate() on a
busy server. Nearly all of its time goes into the per-pixel loops that fill its DataTextures:
{loops}
Edit it so those loops do far less work and the renders look the same:
- make each texture whose pixels do more than a few operations at most 256x256, keeping its UV mapping, repeat and
  filtering so it covers the same area with the same pattern;
- compute what depends only on the row once per row, and what depends only on the column once per texture;
- replace Math.exp, Math.pow and other curves evaluated per pixel with small lookup tables computed once, and read
  noise from a small precomputed table;
- skip a patch's, spot's or line's blending for pixels outside its bounding box;
- keep every texture, color, pattern, part, shape and material; change only how the texture data is computed.

Reply format for this step only: first what you lighten and how (at most 8 short bullets, no code), then edits to
the module, not a new module, as one or more blocks:
<<<<<<< SEARCH
(lines copied exactly from the module)
=======
(the lines that replace them)
>>>>>>> REPLACE
Copy the SEARCH lines character for character, with their indentation, and take enough of them that they occur only
once in the module. Blocks are applied one after another. An empty replacement deletes the lines.

Module:
{source}"""


def speed_repair(loops: list[tuple[str | None, int]], source: str) -> str:
    lines = [f"- the loop in {name or 'the main function'}: about {pixels:,} pixel passes" for name, pixels in loops]
    return SPEED_REPAIR.format(loops="\n".join(lines) if lines else "- (see the texture functions)", source=source)


def vertex_repair(count: int, limit: int, goal: int, source: str) -> str:
    return VERTEX_REPAIR.format(count=count, limit=limit, goal=goal, cut=(100 * (count - goal) + count - 1) // count,
                                source=source)


REWRITE_LINES = REWRITE.replace('''Reply format for this step only: first the differences you found, most damaging first (at most 12 short bullets, no
code), then exactly one ```javascript fenced code block with the complete improved module, not a patch.

Current module:''', '''Reply format for this step only: first the differences you found, most damaging first (at most 12 short bullets, no
code), then edits to the current module, not a new module. Below, every line of the current module starts with a label: its
number, a two-letter check code and a bar, as in 120kf| . Labels are not part of the code. Write each edit as one block:
#EDIT 120kf-134pq
(the lines that take the place of lines 120 to 134)
#END
#ADD 57cd
(new lines that go in after line 57)
#END
Copy the number and code of the first and the last line you replace exactly as shown; for a single line write only that one,
as in #EDIT 120kf. Everything between them is replaced, those two lines included, and nothing outside them, so do not repeat
the line before or after the range. Never quote old lines and never write labels inside a block. Keep each range tight: use
several small blocks rather than one long block that types unchanged lines again. All numbers refer to the module as shown
below, whatever your other blocks do, and no line may be in two blocks. A block with no lines before #END deletes its range.
If most of the module has to change (for example the whole pose or the overall proportions), return the complete module,
without labels, in exactly one ```javascript fenced code block instead of blocks.

Current module, with labels:''')
assert REWRITE_LINES != REWRITE
_RETURN_ONLY = "Return only the JavaScript module: no Markdown fences, no explanation."
_EDIT_STEP = ("In this step you EDIT an existing module: reply in the format the user message asks for (a short list of "
              "differences, then SEARCH/REPLACE edit blocks against the current module), not with a new module.")
_EDIT_STEP_LINES = _EDIT_STEP.replace("SEARCH/REPLACE edit blocks against", "#EDIT and #ADD blocks that name lines of", 1)
assert _EDIT_STEP_LINES != _EDIT_STEP

_GRID_ITEM = """5. The grid: every part must stay recognizable and keep its color. Lighten or lower the metalness of any part that
   goes black there, and complete any back or side that is missing, flat or hollow.

"""
_GRID_ITEM_DARK = """5. The grid: every part must stay recognizable and keep its color. Keep the depth of each color and the metalness
   the target shows: a part that looks dark in the grid is no reason to lighten it or to make it less metallic.
   Complete any back or side that is missing, flat or hollow.

"""


EDIT_LINES = REWRITE_LINES.replace(_GRID_ITEM, _GRID_ITEM_DARK, 1)
assert EDIT_LINES != REWRITE_LINES
WHOLE = """{focus}

Return the complete corrected module in exactly one ```javascript fenced code block.

Module:
{source}"""
VIEWS = ('Current module, in order: 30 degrees left, 30 degrees right, from slightly below, from above; then the second-stage grid.')
PAINTED = (" These four close-ups are drawn on the photo's own background colour so that tones and pale parts compare directly with the photo; the judge's first "
    'stage shows the same views on white.')
PAIRED = (' In each of the four close-ups the target photo, cropped to the object, is on the left and the module from that camera is on the right at the same '
    'size, so compare them part by part.')
FIRST_EDIT = (' First compare the photo with the current model part by part and pick the two or three differences a viewer would notice first: a part the photo '
    'shows that is missing or only a stub or plain block, a part whose colour or material is clearly different, a part with the wrong shape, size or '
    'place, a plain surface where the photo shows a pattern, print or relief. Fix those completely, with real geometry where the photo shows depth, rather '
    'than making many small touches. Add nothing the photo does not show; keep every part that already matches. This is the first look at a first draft. '
    'Correct the outline, the pose and the proportions of the whole object first. Where a part is wrong as a whole, replace all of its lines instead of '
    'adjusting numbers. Change the largest surfaces first: what covers most of the picture and differs from the photo comes before every detail.')
TEXT_BLOCK = ('\n\nVISIBLE TEXT IN THE PHOTO (read once from the photo, letter by letter): reproduce every item below exactly as written here, letter by letter (keep '
    'unusual spellings), in the same place, colour, style and size, and keep all of it in every version of the module; never drop text that another '
    'version had.\n')
UNSTRETCH = (
    ('In this step change only how the proportions are made. The module scales the whole object, or the group that holds it, by different amounts along '
    'different axes. Remove that scale and build the same proportions into the parts by changing the numbers that define them: the size arguments of each '
    'geometry (widths, heights, depths, radii, lengths), the points of profiles, shapes and paths, and the positions of the parts. Do not move the stretch '
    'into another scale: no scale.set, scale.x, scale.y, scale.z or geometry.scale with different values along different axes for this. Keep every other '
    'part, color and material as it is.'),
    ('This step has one job. The module stretches the whole object, or the group that holds all of it, with a scale that differs between the axes (a '
    'scale.set with unequal values, or a scale.x, scale.y or scale.z set on that object). Remove that scale and give the object the same final proportions '
    "through the parts themselves:\n1. Work out the factor the stretch applies along X, along Y and along Z.\n2. Change every part's own size parameters by "
    'those factors: widths, heights and depths, radii and lengths, profile and path points, extrusion depths.\n3. Move every part by the same factors: '
    "multiply each position along X, Y and Z, nested groups and instances included.\n4. For a rotated part, apply the factors along the object's axes, not "
    "along the part's own axes.\n5. Use no scale call with different values along different axes for this, on any object or geometry.\nThen check the "
    'renders against the target: the overall width, height and depth must match it as before. Keep every color, material, texture, count and detail, and '
    'the structure of the code, exactly as they are; change only the numbers this needs.'),
)


def patch_instructions(instructions: str) -> str:
    return instructions.replace(_RETURN_ONLY, _EDIT_STEP, 1)


def line_instructions(instructions: str) -> str:
    return instructions.replace(_RETURN_ONLY, _EDIT_STEP_LINES, 1)


TR_SYSTEM = "You read the visible text on a product photo exactly. Reply with JSON only."
TR_USER = ("List every piece of visible text, number, logo lettering, label or marking on the main object in this photo. Copy each "
           "exactly as printed, letter by letter, even if the spelling looks unusual or the words are not real; do not correct, "
           "complete or translate it. For each item give: text (exact), where (which part and which face of the object), colour "
           "(of the letters and of what is behind them), style (serif, sans, script, bold, engraved, embossed, printed ...), and "
           "size (letter height relative to that part, for example 'about one tenth of the label height'). Leave out text that is "
           "not on the object. Return an empty list when there is none.")


FO_OLD = ("- An object whose height is under half its width or depth is tilted 15 degrees toward the cameras automatically, except\n"
          "  a long thin one (narrow side under a quarter of its long side), which stays level. Do not add or correct that tilt.")
FO_NEW = ("- This object is a thin flat piece that the photo shows face-on: build it standing on its edge with that broad face\n"
          "  toward +Z, as the line above says, even when the photo shows it lying on a surface seen from above. No tilt is\n"
          "  added to it.")
FO_SYSTEM = "You look at one product photo and answer one question about the object in it, in the JSON format asked for."
FO_USER = ("Is the main object one rigid thin flat piece whose broad face the photo shows, such as a disc, plate, coin, "
           "washer, gear, lid, badge, tile or glass pane? A coiled rope or cable, a mattress, cushion, rug, mat, book, box, "
           "bowl, tray with raised sides, or vehicle is not. Answer yes or no.")


def fo_schema() -> dict:
    return {"format": {"type": "json_schema", "name": "face_on", "strict": True, "schema": {
        "type": "object", "additionalProperties": False, "required": ["answer"],
        "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}}}}}


def tr_schema() -> dict:
    item = {"type": "object", "additionalProperties": False, "required": ["text", "where", "colour", "style", "size"],
            "properties": {k: {"type": "string"} for k in ("text", "where", "colour", "style", "size")}}
    return {"format": {"type": "json_schema", "name": "visible_text", "strict": True, "schema": {
        "type": "object", "additionalProperties": False, "required": ["texts"],
        "properties": {"texts": {"type": "array", "items": item}}}}}

DRAFT_GUARD = ("Keep the module compact and finish it: never type out long lists of coordinates, outlines or data "
               "(map or coastline outlines, contours, point clouds, glyph paths, pixel tables). Build such patterns "
               "from a few procedural curves, loops, noise or a short table of at most about 30 points.")

FAC_DOC = """

## Factory library (already in the module: do not define or copy it)

A tested helper library is prepended to your module automatically. Start generate() with `const F = factory404(THREE);`
and build with it, so your code goes into the object's parts, proportions and details instead of plumbing. Use your own
THREE code wherever a part needs a shape the library does not give. Every call is deterministic. Sizes are in your own
units; positions are [x, y, z] arrays; colors are hex numbers.

Materials and surfaces (judges see fine surface detail: give every visible material its real surface):
- `F.mat(color, {kind, color2, rough, metal, bump, repeat, scale, seed, contrast, clearcoat, sheen, opacity, side, emissive, map})`
  -> cached MeshStandard/Physical material. `kind` adds a procedural color texture plus a matching bump map:
  plain noise wood fabric knit leather brushed plastic rubber stone concrete paper ceramic stripes checker grid dots
  tiles quilt perforated scales bark fur. Without `color2` the texture varies a little around `color`; with `color2`
  (the darker/recessed shade) the pattern runs between the two; `repeat` (number or [u, v]) tiles it; `scale` changes the
  pattern frequency (0.5 = coarser); `bump` = bump strength (default 0.6, 0 = none); `contrast` scales the color
  variation; `opacity` < 1 = transparent; `side: 'double'` for open thin sheets; `clearcoat` (0-1) for glossy
  lacquer/ceramic; `map` = your own DataTexture instead of a kind.
- `F.paint(size, bgColor, (set, rect, disc, n) => {...})` -> DataTexture for labels, prints, dials, logos: `set(x, y, hex)`,
  `rect(x0, y0, x1, y1, hex)`, `disc(cx, cy, r, hex)`; pixel y runs downward. Use with `F.mat(0xffffff, {map})`.
- `F.tex(kind, {color, color2, size, repeat, scale})` -> {map, bump} if you need the raw textures. Texture memory is
  limited (4 MB): each kind at the default size 256 costs 0.5 MB, so use at most about six textured kinds, `size: 128` for small parts.

Geometry (all return BufferGeometry with UVs and normals):
- `F.rbox(w, h, d, r, seg)` box with rounded edges of radius r. `F.cushion(w, h, d, puff, r)` soft bulging pad/seat/pillow.
- `F.extrude(outline, depth, bevel, holes)` flat part from a 2D outline (array of [x, y] or a THREE.Shape), centered on z,
  rounded bevel; `holes` = arrays of [x, y] for real through-openings. Outlines: `F.rrectPts(w, h, r)`, `F.circlePts(r, n, cx, cy)`,
  or your own points. `F.shape(pts, holes)` -> THREE.Shape.
- `F.lathe([[radius, y], ...], {wall, seg, smooth, closed})` turned/round part from a bottom-to-top profile, spline-smoothed;
  `wall: t` makes a hollow vessel (cup, bowl, vase, pot, lampshade) with real wall thickness t, a rounded rim and a floor.
- `F.tube([[x, y, z], ...], r, {closed, seg, rseg, tension})` smooth tube through points (handles, cables, frames, rails,
  rims, straps); r may be a function t -> radius (0..1 along the tube) for tapering.
- `F.loft([{y, w, d, r, x, z}, ...], n)` smooth body through stacked rounded-rectangle cross-sections (bodies, bottles,
  shoes, seats, hulls, handles); r = corner radius of each section.
- `F.blob(sx, sy, sz, amp, seed)` organic ellipsoid with noise bumps (rocks, food, animal parts, foliage clumps).
- `F.deform(geometry, (v, i) => {...})` displace vertices of any well-segmented geometry (bend, taper, twist, dent, wave).
- `F.noise(x, y, seed)`, `F.fbm(x, y, seed, octaves)`, `F.hash(x, y, seed)` deterministic 0..1 noise for your own code.

Placement:
- `F.add(parent, geometryOrMesh, material, [x, y, z], [rx, ry, rz], scale)` -> Mesh added to parent.
- `F.rod(a, b, r, material, r2)` -> cylinder Mesh from point a to point b (legs, spokes, struts, pins); add it yourself.
- `F.group(parent, [x, y, z], [rx, ry, rz])` -> Group. `F.repeat(parent, geometry, material, n, (i, dummy) => {...})` one
  InstancedMesh: set dummy.position/rotation/scale per copy (bolts, buttons, slats, keys, studs, stones).
  `F.ring(parent, geometry, material, n, radius, y, a0)` n copies around the Y axis facing out.
- `F.seam(parent, [[x, y, z], ...], width, color)` thin dark groove/stitch/panel-gap line along points.

Example opening:
```
export default function generate(THREE) {
  const F = factory404(THREE);
  const root = new THREE.Group();
  const leather = F.mat(0x6b3b22, { kind: 'leather', rough: 0.55 });
  F.add(root, F.cushion(0.9, 0.16, 0.8, 0.25), leather, [0, 0.45, 0]);
  ...
  return root;
}
```"""
