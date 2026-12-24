package ua.ztu.cardioguard.service;

import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;
import ua.ztu.cardioguard.config.CardioguardProperties;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.dto.PatientDtos.CreatePatientRequest;
import ua.ztu.cardioguard.dto.PatientDtos.PatientResponse;
import ua.ztu.cardioguard.dto.PatientDtos.PatientSummaryResponse;
import ua.ztu.cardioguard.dto.PatientDtos.UpdateThresholdRequest;
import ua.ztu.cardioguard.repository.ClinicalAlertRepository;
import ua.ztu.cardioguard.repository.ClinicalReportRepository;
import ua.ztu.cardioguard.repository.PatientProfileRepository;
import ua.ztu.cardioguard.repository.UserRepository;
import ua.ztu.cardioguard.security.Auditable;
import ua.ztu.cardioguard.security.UserPrincipal;

@Service
public class PatientService {

    private final PatientProfileRepository patientProfileRepository;
    private final ClinicalAlertRepository clinicalAlertRepository;
    private final ClinicalReportRepository clinicalReportRepository;
    private final UserRepository userRepository;
    private final PiiCryptoService piiCryptoService;
    private final CardioguardProperties properties;

    public PatientService(
            PatientProfileRepository patientProfileRepository,
            ClinicalAlertRepository clinicalAlertRepository,
            ClinicalReportRepository clinicalReportRepository,
            UserRepository userRepository,
            PiiCryptoService piiCryptoService,
            CardioguardProperties properties
    ) {
        this.patientProfileRepository = patientProfileRepository;
        this.clinicalAlertRepository = clinicalAlertRepository;
        this.clinicalReportRepository = clinicalReportRepository;
        this.userRepository = userRepository;
        this.piiCryptoService = piiCryptoService;
        this.properties = properties;
    }

    @Transactional(readOnly = true)
    public List<PatientSummaryResponse> listForDoctor(UserPrincipal principal) {
        return patientProfileRepository
                .findByAssignedDoctorIdOrderByCreatedAtDesc(principal.getId())
                .stream()
                .map(this::toSummary)
                .toList();
    }

    @Transactional(readOnly = true)
    @Auditable(action = "VIEW_PATIENT", targetParam = "patientId")
    public PatientResponse getPatient(UUID patientId, UserPrincipal principal) {
        return toResponse(loadOwned(patientId, principal));
    }

    @Transactional
    @Auditable(action = "CREATE_PATIENT")
    public PatientResponse create(CreatePatientRequest request, UserPrincipal principal) {
        User doctor = userRepository.findById(principal.getId())
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.UNAUTHORIZED, "User not found"));
        PatientProfile patient = new PatientProfile();
        patient.setAssignedDoctor(doctor);
        patient.setTelemetryToken(UUID.randomUUID());
        patient.setEncryptedFullName(piiCryptoService.encrypt(request.fullName()));
        if (request.medicalHistory() != null && !request.medicalHistory().isBlank()) {
            patient.setEncryptedMedicalHistory(piiCryptoService.encrypt(request.medicalHistory()));
        }
        patient.setBirthYear(request.birthYear());
        patient.setBiologicalSex(request.biologicalSex());
        patient.setAlertThreshold(normalizeThreshold(
                request.alertThreshold() != null
                        ? request.alertThreshold()
                        : properties.alert().defaultThreshold()));
        patient.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));
        return toResponse(patientProfileRepository.save(patient));
    }

    @Transactional
    @Auditable(action = "CHANGE_THRESHOLD", targetParam = "patientId")
    public PatientResponse updateThreshold(
            UUID patientId,
            UpdateThresholdRequest request,
            UserPrincipal principal
    ) {
        PatientProfile patient = loadOwned(patientId, principal);
        patient.setAlertThreshold(normalizeThreshold(request.alertThreshold()));
        return toResponse(patientProfileRepository.save(patient));
    }

    @Transactional
    @Auditable(action = "DELETE_PATIENT", targetParam = "patientId")
    public Map<String, Object> delete(UUID patientId, UserPrincipal principal) {
        PatientProfile patient = loadOwned(patientId, principal);
        UUID telemetryToken = patient.getTelemetryToken();
        long alertsDeleted = clinicalAlertRepository.deleteByPatientId(patient.getId());
        long reportsDeleted = clinicalReportRepository.deleteByPatientId(patient.getId());
        patientProfileRepository.delete(patient);

        Map<String, Object> result = new LinkedHashMap<>();
        result.put("patientId", patientId);
        result.put("telemetryToken", telemetryToken);
        result.put("alertsDeleted", alertsDeleted);
        result.put("reportsDeleted", reportsDeleted);
        return result;
    }

    @Transactional(readOnly = true)
    public PatientProfile loadOwned(UUID patientId, UserPrincipal principal) {
        if (principal.getRole() == ua.ztu.cardioguard.domain.Role.ROLE_ADMIN) {
            return patientProfileRepository.findById(patientId)
                    .orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND, "Patient not found"));
        }
        return patientProfileRepository.findByIdAndAssignedDoctorId(patientId, principal.getId())
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.FORBIDDEN, "Access to patient denied"));
    }

    @Transactional(readOnly = true)
    public PatientProfile requireByTelemetryToken(UUID telemetryToken) {
        return patientProfileRepository.findByTelemetryToken(telemetryToken)
                .orElseThrow(() -> new ResponseStatusException(
                        HttpStatus.NOT_FOUND, "Unknown telemetry_token"));
    }

    private double normalizeThreshold(double raw) {
        double value = raw > 1.0 ? raw / 100.0 : raw;
        if (value < 0.35 || value > 0.95) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "alertThreshold out of range");
        }
        return value;
    }

    private PatientSummaryResponse toSummary(PatientProfile patient) {
        return new PatientSummaryResponse(
                patient.getId(),
                patient.getTelemetryToken(),
                piiCryptoService.decrypt(patient.getEncryptedFullName()),
                patient.getAlertThreshold(),
                patient.getBirthYear(),
                patient.getBiologicalSex()
        );
    }

    private PatientResponse toResponse(PatientProfile patient) {
        return new PatientResponse(
                patient.getId(),
                patient.getTelemetryToken(),
                piiCryptoService.decrypt(patient.getEncryptedFullName()),
                piiCryptoService.decrypt(patient.getEncryptedMedicalHistory()),
                patient.getBirthYear(),
                patient.getBiologicalSex(),
                patient.getAlertThreshold(),
                patient.getAssignedDoctor().getId()
        );
    }
}
