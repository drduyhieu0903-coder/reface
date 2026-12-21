# Screenshot review

## ROUND 1
Seen in one second: a calm teal clinical work queue with one clear upload action and persistent navigation.
Idea: the calibrated ArUco model is the working object, supported by the clinical record rather than simulated marketing proof.
Live thing: real protected 3D geometry and manual raycast measurements; actual uploads and backend-generated marker assets.
Layout words by route: reconstructions=table / detail=geometry-stage / analysis=split-form-results / markers=generator-and-print-list / workspace=inspection-tabs / studio=operations-and-derived-preview / settings=connection-and-privacy.
Scores (application-adjusted): design 7.5 · usability 8 · creativity 6.5 · content 8 → overall 7.5.
Caps applied: marketing photography and hero/motion quotas are inapplicable to this root data-ui clinical application. Real table/form/interface lines are retained. No patient photography is added merely to satisfy a marketing meter.
Top three problems and fixes:
- Duplicate promotional wording above a genuine queue: removed the eyebrow and changed the heading to descriptive “Tổng quan tái tạo”.
- Transient entrance opacity in mobile screenshot: capture under reduced-motion media so evidence shows the final accessible layout, not an animation intermediate.
- Modal content outside root interface boundary: explicitly marked focus-managed Radix portal content data-ui; tested mobile width and keyboard Escape.

## Gate / evidence
- Skill static lint: 0 FAIL, 1 WARN. The remaining em-dash warning comes from unavailable-value placeholders and progress copy, not repeated marketing punctuation; retained for explicit missing data.
- Skill inspect.mjs was attempted but its zero-dependency CDP helper timed out at Page.enable. It did not produce a passing report and no passing inspector claim is made.
- Independent real Google Chrome Playwright tests provide desktop/tablet/mobile screenshots (1440, 768, 390), assert document has no horizontal overflow, verify mobile modal width, and exercise upload, progress, deletion confirmation, protected MTL/texture loading and viewer cleanup.
- Live API screenshots use an actual local authenticated FastAPI instance with no patient fixture records. Synthetic video/triangle/tetrahedron/colored texture fixtures exist only inside browser tests; they are never application fallback content.
- No external pictures, font services or model imagery. No image credits required.

## Capture regression follow-up
A later Chrome fullPage screenshot incorrectly repeated the first 200-pixel header strip at y=873. A pixel-level regression check reproduced a 1.0 matching-ink score. Direct browser inspection proved the actual DOM had exactly one shell, brand, header and footer (footer y=1042.44, document height1094); the application itself was not duplicated. Capturing a single viewport expanded to the document height, after fonts and two animation frames settle, removes Chrome's tiled fullPage compositor seam. The shared capture helper now uses this path and restores the original viewport afterward. A permanent pixel-repetition test and DOM singleton/footer-order test guard the evidence seam. Production React source was not changed for this capture-only issue.

## Remaining limitations
Empty states are intentionally sparse because no patient data is fabricated. The supplied backend report keys are rendered faithfully, so some metric keys remain technical English. Specialized legacy sculpting/automatic-flap widgets are not represented as implemented. Current ruler polylines are selected chords, not surface geodesics; polygon area is projected geometry only. These boundaries are visible in interface copy and documented in the application README.
