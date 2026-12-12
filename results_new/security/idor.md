# IDOR / ownership ACL (Session 6)

## Production gate

**`PatientService.loadOwned(patientId, principal)`** is the ACL used by
controllers/services (patients, alerts, telemetry control, SOAP, PDF).

- Doctor: `findByIdAndAssignedDoctorId` → missing → **403**
- Admin: `findById` → missing → **404**

`OwnershipGuard` implements the same rule but is **not wired** into request
handlers (only unit-tested). Do not cite it as the runtime ACL.

## Tests

| Case | Coverage |
|------|----------|
| GET patient foreign doctor | `PatientApiIT` |
| DELETE patient foreign | `PatientApiIT` |
| Alerts list foreign | `AlertApiIT` |
| Telemetry control foreign | `TelemetryControlApiIT` |
| SOAP generate / get / PDF foreign | `ClinicalReportApiIT.soapGetAndPdf_foreignDoctor_forbidden` |
| Unit loadOwned | `PatientServiceLoadOwnedTest` |

UUID of patient/report is **not** treated as a capability for doctors.
