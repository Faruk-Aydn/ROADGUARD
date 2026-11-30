# ROADGUARD — ANTIGRAVITY UI/UX IMPLEMENTATION INSTRUCTIONS

## 1. Your role

You are the senior frontend engineer and UI/UX implementation engineer responsible for building the complete RoadGuard web application.

RoadGuard is a professional road damage detection, mapping, monitoring and maintenance prioritization platform.

The application must look and behave like a real municipal infrastructure management SaaS product, not a student demo or generic admin template.

## 2. Mandatory design decisions

- Theme: Light only.
- Design character: Corporate, professional, clean and data-oriented.
- Primary sidebar: Dark navy (#14243A).
- Main background: #F4F6FA.
- Card background: #FFFFFF.
- Primary action: #2563EB.
- Secondary accent: #0D9488.
- Main text: #172033.
- Secondary text: #64748B.
- Borders: #E2E8F0.
- Font: Inter.
- Icons: Lucide.
- Charts: Recharts.
- Maps: Leaflet + OpenStreetMap.

Do not introduce unrelated colors or inconsistent component styles.

Define centralized design tokens using CSS variables or the project's existing theme system. All pages must use the same tokens.

## 3. Application layout

Build a reusable application shell.

Desktop:
- Fixed sidebar: 250px.
- Collapsed sidebar: 76px.
- Header: 64px.
- Main content horizontal padding: 28px.
- Card radius: 12px.
- Card padding: 20px.
- Standard spacing: 16px and 24px.

Mobile:
- Sidebar becomes a drawer.
- Header remains accessible.
- Tables become responsive.
- No horizontal overflow.
- Camera and map views adapt to screen size.

Sidebar navigation:
1. Genel Bakış
2. Canlı Analiz
3. Hasar Tespitleri
4. Hasar Haritası
5. Raporlama
6. Model ve Sistem
7. Ayarlar

All navigation items must route to real pages.

## 4. Required pages

### Dashboard
- KPI cards for total detections, critical incidents, planned maintenance and completed maintenance.
- Detection trend chart.
- Damage type distribution chart.
- Recent detections table.
- Critical incidents panel.
- Backend/model health indicator.

### Live Analysis
- Source selection: camera, uploaded video, demo video.
- Large processed video display.
- Bounding boxes and class labels.
- Confidence scores.
- FPS and inference latency.
- Start, pause and stop controls.
- Current detection statistics.
- Recent event list.

The displayed video must be the actual processed video stream from the backend. Do not replace it with a static image or fake animation.

Use a suitable streaming mechanism such as MJPEG or WebSocket. Keep the implementation consistent with the backend architecture.

Demo mode must always be visibly labeled as DEMO.

### Detection Management
- Paginated detection table.
- Search and filters.
- Damage type, priority, date and status filters.
- Evidence thumbnail.
- CSV export.
- Detail navigation.

### Detection Detail
- Original evidence image.
- Annotated evidence image.
- Detection class and confidence.
- Priority score and explanation.
- Timestamp and optional GPS.
- Model version.
- Maintenance status controls.
- Status history and user notes.

### Damage Map
- Leaflet and OpenStreetMap.
- Color-coded markers by priority.
- Marker popup with evidence and incident details.
- Filters by date, type, priority and status.
- No fabricated GPS coordinates.
- Records without GPS must be accessible in a separate list.

### Reports
- Detection trends.
- Damage distribution.
- Priority distribution.
- Maintenance completion statistics.
- Date range selection.
- CSV export.

### Model and System
- Model loading status.
- Model name and version.
- Class mapping.
- Confidence threshold.
- FPS and inference latency.
- Camera and video source status.
- Backend/database health.
- Recent errors.

### Settings
- Profile.
- Application settings.
- Detection threshold settings, if supported by backend.
- Evidence retention settings, if supported.
- Session controls.

## 5. Frontend implementation

Preferred stack:
- React
- TypeScript
- Vite
- Tailwind CSS
- React Router
- Recharts
- Leaflet
- Lucide icons

Reuse the existing repository's working framework and conventions if already established. Do not rewrite the project unnecessarily.

Build reusable components:
- AppLayout
- Sidebar
- Header
- StatCard
- DataTable
- StatusBadge
- PriorityBadge
- ConfidenceIndicator
- FilterBar
- DateRangePicker
- EvidenceViewer
- LiveVideoPlayer
- MapIncidentMarker
- LoadingState
- EmptyState
- ErrorState
- ConfirmDialog

Use strongly typed API response models.

Do not put all page logic into a single component. Keep pages, components, API services, hooks and types separated.

## 6. Backend integration

The frontend must communicate with the real backend.

Use a centralized API client. Keep API base URL configurable through environment variables.

Use versioned API paths under /api/v1.

Handle:
- Loading states.
- Empty responses.
- Validation errors.
- Network errors.
- Authentication/authorization errors.
- Server errors.
- Pagination.
- UTC timestamps.

Do not hardcode fake records into production components.

If sample data is necessary for development, place it in clearly identified mock/demo fixtures and never confuse it with real backend responses.

## 7. Real-time stream requirements

The live analysis page must show processed frames from the actual inference pipeline.

The frontend must:
- Connect to the backend stream.
- Display connection state.
- Show processed video frames.
- Receive detection metadata.
- Update counters without refreshing the page.
- Handle disconnections.
- Allow the user to stop the stream cleanly.

Do not simulate FPS or detection events.

If the model is unavailable, show a clear error state.

## 8. UX and accessibility

- All visible UI text must be in Turkish.
- Use consistent spacing and alignment.
- Use clear labels and tooltips.
- Provide confirmation for destructive or irreversible actions.
- Provide loading, error and empty states on every data-driven page.
- Use semantic HTML and accessible labels.
- Maintain adequate text/background contrast.
- Avoid excessive animations.
- Avoid unnecessary gradients, glassmorphism and decorative effects.
- Do not use emojis as interface icons.

## 9. Data visualization rules

- Confidence is not priority.
- Display confidence as a percentage.
- Display priority as a separate score/category.
- Do not fabricate chart values.
- Empty datasets must produce a useful empty state.
- Chart labels, tooltips and legends must be in Turkish.

## 10. Implementation workflow

Work in phases:

Phase 1:
- Inspect the existing repository.
- Identify the current stack.
- Report existing functionality.
- Preserve working code.

Phase 2:
- Implement design tokens.
- Implement AppLayout, Sidebar and Header.
- Implement routing and responsive layout.

Phase 3:
- Implement Dashboard and shared components.

Phase 4:
- Implement Detection Management and Detection Detail.

Phase 5:
- Implement Live Analysis and real-time streaming integration.

Phase 6:
- Implement Damage Map.

Phase 7:
- Implement Reports, Model/System and Settings.

Phase 8:
- Connect all pages to real backend endpoints.
- Implement error handling and loading states.

Phase 9:
- Test all user flows.
- Fix responsive layout issues.
- Verify that every button and filter works.
- Verify there are no fake production metrics.

Do not mark a phase complete until its functionality has been tested.

## 11. Final acceptance criteria

The implementation is complete only when:

- All required pages exist.
- All navigation works.
- All pages follow the approved design system.
- The interface is responsive.
- Backend data is displayed correctly.
- Detection filters and pagination work.
- Detection detail pages work.
- Map markers use real coordinates.
- Live analysis displays actual processed frames.
- Start and stop controls work.
- FPS and latency are measured values.
- CSV export works.
- Loading, empty and error states exist.
- No fake inference is presented as real inference.
- No nonfunctional buttons remain.
- README contains setup and execution instructions.

First inspect the repository and report your findings. Then implement the application incrementally without deleting existing working functionality.