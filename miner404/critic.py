from __future__ import annotations

import json
from collections.abc import Sequence

from . import prompts

EFFORT, OUTPUT = "high", 3000
SYSTEM = "You compare a 3D model with a photo of the object it copies and say what a viewer sees at first glance."
QUESTION = ("The picture compares a target photo (right, on white) with a 3D model of it: the large gray panel in the middle is the model's best view, the six small ones at the left edge show the same model"
            " from its front, side, underside, back, top and three-quarter front. Act as the strict eye of a competition judge who sees the pair only at this size. Name the most visible ways in which the model"
            " falls short of the target, the strongest first, at most six. Judge silhouette and proportions of each part, arrangement, distinctive parts and details, colors and materials, and look in the small"
            " views for broken, missing, flat or disconnected geometry. Allow for camera and lighting. For each write one line: the part - what the target shows - what the model shows. Leave out anything a"
            " viewer would not notice at this size. Then write one last line that starts with KEEP: and names up to five things the model already shows as well as the target at this size, which a repair must not"
            " weaken: grain, wear, spots, creases, seams, patterns, thin lines, sharp edges, contrast between parts, shiny metal, clear glass. No introduction.")
FIX = """ The judge sees the module only as in the last picture: small, beside the photo at the same size. A strict judge looked at that picture and named what makes this
module lose, the strongest first:
{faults}
Check each point against the large pictures of the photo and fix every one that is true, completely, so that a viewer of the small picture no longer sees it: where a
part has the wrong shape, rebuild it with the right one instead of adjusting numbers; where a print, face or pattern is blurred or sparse, draw it again, sharper and
complete; where a color, metal or glass looks different, change that material on every part that uses it. These points come before anything else you notice. Keep
every part that already matches exactly as it is, and add nothing the photo does not show.
Repairs like this one usually fail for one reason: while they fix a point, they smooth, blur, fade or thin out detail that was already good, and the judge then prefers
the old module. So whatever the module shows well now stays at least as strong and as sharp as it is: grain, scratches, wear, spots, creases, folds, seams, ribs, thin
lines, patterns, sharp edges, the contrast between light and dark parts, shiny metal, clear glass; the line KEEP names the most important of them. Where marks are too
large, too dark or too regular, give them the right size, color and spread, but do not leave the surface plain. Where an edge is ragged, make it clean and keep it sharp."""

_BEFORE = """The images above are the target, then the current module close up from the judge's four front cameras in this order:
30 degrees left, 30 degrees right, from slightly below, from above. Each close-up shows the module at the judge's
resolution, so judge its fine detail from these. The last image is the judge's second-stage grid: bright neutral light on
gray, with views around the object."""
_SEEN = """The images above are the target, then the current module beside the photo, drawn by the photo's own camera: the whole object,
then its two halves enlarged, the photo always on the left and the module on the right at the same scale and place. The next
image shows the module on gray in the judge's bright neutral light from its other cameras: front, side, underside, back, top
and three-quarter."""
EDIT = prompts.EDIT_LINES.replace(_BEFORE, _SEEN, 1)
assert _SEEN in EDIT
PAIR = ("Current module beside the photo. In each of the next {count} images the target photo is on the left and the module on the right, drawn by the photo's own camera "
        "({side}, {height}), at the same size and place, so compare them part by part: the whole object first, then its {parts} enlarged.")
RING = "The module from the judge's other cameras (the names are written in the corners)."
ALONE = "The judge's own picture of the module: its best view and six small views, beside the photo at the same size."

CHOOSER_OUTPUT = 1000
CHOOSER = "You compare two computer models with a photo of the object they copy. You look at each model from all sides and answer in JSON."
STRICT = ("The page is one row. The square on white in the middle is a photo of an object. The large grey squares next to it are two computer models that try to copy this object, and the six "
          "small squares at each end show the same model from other sides.\n"
          "Decide which model copies the photographed object more truly as one solid thing. Look at the outline and the proportions, how the parts are arranged, the parts and details that make "
          "this object recognisable, and its colours and materials. In the small squares look for geometry that is broken, missing, flat or not attached. The angle and the light may differ.\n"
          'Answer "left" or "right" only when that model is clearly better overall, even if both have faults. Answer "neither" when they are about as good as each other or their strengths '
          "cancel out. Small differences do not decide.")
CLOSE = ("In the middle, on white, is a photo of an object. On each side of it, on grey, is a computer model that tries to copy this object: a large picture taken from where the "
         "photo was taken, and next to it six small pictures of the same model from the front, from its left, from below, from behind, from above and from the front corner.\n"
         "Which of the two is the better copy of the photographed object? Weigh the outline and the proportions first, then whether every part you notice in the photo is there, in its "
         "place, with the right size and shape, then colours, materials and patterns. Use the small pictures to see whether the model holds together as a solid object: parts that are "
         "missing, flat, torn or hanging in the air count against it. A slightly different angle or light does not matter.\n"
         'Answer "left" or "right" when one of them is plainly the better copy, and "neither" when they are about equally good or each is better in something else.')
LOOKS = ((STRICT, 196, 97, 2), (CLOSE, 294, 145, 4))
FORM = {"format": {"type": "json_schema", "name": "better_copy", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["better"], "properties": {"better": {"type": "string", "enum": ["left", "right", "neither"]}}}}}


def camera_words(az: float, el: float) -> tuple[str, str]:
    side = "straight at the front" if abs(az) < 5 else f"{abs(az):.0f} degrees to the {'right' if az > 0 else 'left'} of the front"
    height = "level with the object" if abs(el) < 4 else f"{abs(el):.0f} degrees {'above' if el > 0 else 'below'} level"
    return side, height


def lead(texts: Sequence[str | None]) -> int:
    total = 0
    for number, text in enumerate(texts):
        try:
            said = json.loads(text or "")["better"]
        except (ValueError, TypeError, KeyError):
            continue
        total += {"left": 1, "right": -1}.get(said, 0) * (1 if number % 2 == 0 else -1)
    return total
