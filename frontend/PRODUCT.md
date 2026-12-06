# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
- Primary (confirmed): a patient on their own phone, photographing themselves with the front camera at home, without help. They need to take usable photos the first time and understand each correction.
- Also present (from repo evidence): the team demoing the flow on a laptop for a hackathon jury and for clinic visitors.

## Product Purpose
"3B Burun Simülasyonu" turns three photos of one person into a textured, editable 3D head. The photos are front, right ~45° and left ~45°; profiles and an under-chin view are optional. The user then reshapes the nose with sliders, compares it with the original from the same camera, and exports the result. Success on the capture step means: the photos are good enough that the reconstruction does not fail or need a retake.

## Positioning
The model is personal: it is built from the user's own photos, and the texture comes from those same photos. It is not a generic face filter. Capture quality decides everything that follows, so the capture step guides and checks the user live.

## Operating Context
- The capture is mostly done on a phone (mobile web, front camera, often indoors in mixed light). Laptop webcam is the demo path.
- The phone sends photos to a FastAPI server on the team's computer over the local network (`POST /reconstructions`, multipart). The camera requires HTTPS or localhost.
- Turkish UI throughout.

## Capabilities and Constraints
- Required views: `front`, `right_45`, `left_45`. Optional views: `right_90`, `left_90`, `base` (under-chin). `base` is a contract extension that the team has not yet approved.
- Guided camera capture runs on-device with MediaPipe (Apache-2.0). It checks pose, stillness and sharpness and takes the frame automatically. Nothing goes to a CDN.
- Photo rules: no glasses; the forehead must be visible (no hair or hat covering it). These are checked live in the camera, and uploaded files are checked too.
- Model creation never starts automatically; the user starts it.
- Vanilla TypeScript component system, Tailwind tokens, Three.js. No UI framework.

## Brand Commitments
- Name: "3B Burun Simülasyonu". Clinical, calm and polite tone. The user asked for the capture flow to feel "kibar, sinematik ve profesyonel", not "AI-made".

## Evidence on Hand
- A demo 3D head (`backend/api/samples/95_real_person.glb`) and photos rendered from it. Personal sample photos in `public/samples` are gitignored and must not be published.
- No testimonials, clinic partners, accuracy figures or timing benchmarks exist. Do not invent any.

## Product Principles
1. Capture quality first: every rule is explained at the moment it matters, with a way to fix it.
2. Never act behind the user's back: no automatic model creation, no silent overwrites, and cancel means unchanged.
3. Privacy by default: analysis runs on-device and nothing is sent to third parties.
4. Calm guidance: one instruction at a time, and the system's attention is visible.

## Accessibility & Inclusion
- Must work one-handed on a phone. Instructions must be readable at arm's length.
- Respect `prefers-reduced-motion`. Warnings must not rely on colour alone.
