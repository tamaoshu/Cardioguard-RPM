package ua.ztu.cardioguard.service;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;
import ua.ztu.cardioguard.config.CardioguardProperties;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.repository.ClinicalAlertRepository;
import ua.ztu.cardioguard.repository.ClinicalReportRepository;
import ua.ztu.cardioguard.security.Auditable;
import ua.ztu.cardioguard.security.UserPrincipal;

@Service
public class DemoPatientResetService {

    private final PatientService patientService;
    private final ClinicalAlertRepository clinicalAlertRepository;
    private final ClinicalReportRepository clinicalReportRepository;
    private final AlertService alertService;
    private final CardioguardProperties properties;

    public DemoPatientResetService(
            PatientService patientService,
            ClinicalAlertRepository clinicalAlertRepository,
            ClinicalReportRepository clinicalReportRepository,
            AlertService alertService,
            CardioguardProperties properties
    ) {
        this.patientService = patientService;
        this.clinicalAlertRepository = clinicalAlertRepository;
        this.clinicalReportRepository = clinicalReportRepository;
        this.alertService = alertService;
        this.properties = properties;
    }

    @Transactional
    @Auditable(action = "CLEAR_DEMO_RECORDS", targetParam = "patientId")
    public Map<String, Object> clearDemoRecords(UUID patientId, UserPrincipal principal) {
        PatientProfile patient = patientService.loadOwned(patientId, principal);
        UUID demoToken = properties.seed().patientTelemetryToken();
        if (demoToken == null || !demoToken.equals(patient.getTelemetryToken())) {
            throw new ResponseStatusException(
                    HttpStatus.FORBIDDEN,
                    "Session reset is allowed only for the seeded demo patient"
            );
        }

        long alertsDeleted = clinicalAlertRepository.deleteByPatientId(patient.getId());
        long reportsDeleted = clinicalReportRepository.deleteByPatientId(patient.getId());
        alertService.resetConsecutiveCritical(patient.getTelemetryToken());

        Map<String, Object> result = new LinkedHashMap<>();
        result.put("patientId", patient.getId());
        result.put("telemetryToken", patient.getTelemetryToken());
        result.put("alertsDeleted", alertsDeleted);
        result.put("reportsDeleted", reportsDeleted);
        return result;
    }
}
