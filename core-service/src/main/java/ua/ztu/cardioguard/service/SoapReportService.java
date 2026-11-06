package ua.ztu.cardioguard.service;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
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
import ua.ztu.cardioguard.domain.ClinicalReport;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.dto.ReportDtos.ReportResponse;
import ua.ztu.cardioguard.dto.ReportDtos.ReportSummary;
import ua.ztu.cardioguard.repository.ClinicalReportRepository;
import ua.ztu.cardioguard.repository.UserRepository;
import ua.ztu.cardioguard.security.Auditable;
import ua.ztu.cardioguard.security.UserPrincipal;
import ua.ztu.cardioguard.service.AiDspSoapClient.SoapLlmResult;

@Service
public class SoapReportService {

    private final PatientService patientService;
    private final SessionMetricsAggregator sessionMetricsAggregator;
    private final AiDspSoapClient aiDspSoapClient;
    private final ClinicalReportRepository clinicalReportRepository;
    private final UserRepository userRepository;
    private final CardioguardProperties properties;
    private final ObjectMapper objectMapper;

    public SoapReportService(
            PatientService patientService,
            SessionMetricsAggregator sessionMetricsAggregator,
            AiDspSoapClient aiDspSoapClient,
            ClinicalReportRepository clinicalReportRepository,
            UserRepository userRepository,
            CardioguardProperties properties,
            ObjectMapper objectMapper
    ) {
        this.patientService = patientService;
        this.sessionMetricsAggregator = sessionMetricsAggregator;
        this.aiDspSoapClient = aiDspSoapClient;
        this.clinicalReportRepository = clinicalReportRepository;
        this.userRepository = userRepository;
        this.properties = properties;
        this.objectMapper = objectMapper;
    }

    @Transactional
    @Auditable(action = "GENERATE_SOAP", targetParam = "patientId")
    public ReportResponse generateSoap(UUID patientId, Integer sessionMinutes, UserPrincipal principal) {
        PatientProfile patient = patientService.loadOwned(patientId, principal);
        User doctor = userRepository.findById(principal.getId())
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.UNAUTHORIZED, "User not found"));

        int minutes = sessionMinutes != null
                ? sessionMinutes
                : properties.soap().defaultSessionMinutes();
        Map<String, Object> metrics = new LinkedHashMap<>(
                sessionMetricsAggregator.aggregate(patient, minutes)
        );

        SoapLlmResult llm;
        try {
            llm = aiDspSoapClient.generateSoap(stripIdentity(metrics));
        } catch (Exception ex) {
            throw new ResponseStatusException(
                    HttpStatus.BAD_GATEWAY,
                    "SOAP generation unavailable: " + ex.getMessage()
            );
        }

        metrics.put("llm_source", llm.source());

        ClinicalReport report = new ClinicalReport();
        report.setPatient(patient);
        report.setDoctor(doctor);
        report.setSoapSummaryText(llm.soapSummaryText());
        report.setSessionMetricsJson(toJson(metrics));
        report.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));
        ClinicalReport saved = clinicalReportRepository.save(report);
        return toResponse(saved, llm.source());
    }

    @Transactional(readOnly = true)
    public List<ReportSummary> listForPatient(UUID patientId, UserPrincipal principal) {
        PatientProfile patient = patientService.loadOwned(patientId, principal);
        return clinicalReportRepository.findByPatientIdOrderByCreatedAtDesc(patient.getId())
                .stream()
                .map(r -> new ReportSummary(r.getId(), patient.getId(), r.getCreatedAt()))
                .toList();
    }

    @Transactional(readOnly = true)
    @Auditable(action = "VIEW_REPORT", targetParam = "reportId")
    public ReportResponse getReport(UUID patientId, UUID reportId, UserPrincipal principal) {
        PatientProfile patient = patientService.loadOwned(patientId, principal);
        ClinicalReport report = clinicalReportRepository.findByIdAndPatientId(reportId, patient.getId())
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND, "Report not found"));
        return toResponse(report, extractSource(report));
    }

    @Transactional(readOnly = true)
    public ClinicalReport loadOwnedReport(UUID reportId, UserPrincipal principal) {
        ClinicalReport report = clinicalReportRepository.findById(reportId)
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND, "Report not found"));
        patientService.loadOwned(report.getPatient().getId(), principal);
        return report;
    }

    private ReportResponse toResponse(ClinicalReport report, String llmSource) {
        return new ReportResponse(
                report.getId(),
                report.getPatient().getId(),
                report.getDoctor().getId(),
                report.getSoapSummaryText(),
                fromJson(report.getSessionMetricsJson()),
                llmSource,
                report.getCreatedAt()
        );
    }

    private static Map<String, Object> stripIdentity(Map<String, Object> metrics) {
        Map<String, Object> copy = new LinkedHashMap<>(metrics);
        copy.remove("full_name");
        copy.remove("patient_name");
        copy.remove("email");
        copy.remove("medical_history");
        return copy;
    }

    private String toJson(Map<String, Object> metrics) {
        try {
            return objectMapper.writeValueAsString(metrics);
        } catch (JsonProcessingException ex) {
            throw new ResponseStatusException(HttpStatus.INTERNAL_SERVER_ERROR, "Cannot serialize metrics");
        }
    }

    private Map<String, Object> fromJson(String json) {
        try {
            return objectMapper.readValue(json, new TypeReference<>() {
            });
        } catch (Exception ex) {
            return Map.of();
        }
    }

    private String extractSource(ClinicalReport report) {
        Object source = fromJson(report.getSessionMetricsJson()).get("llm_source");
        return source == null ? "unknown" : String.valueOf(source);
    }
}
