package ua.ztu.cardioguard.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import org.springframework.http.HttpStatus;
import org.springframework.web.server.ResponseStatusException;
import ua.ztu.cardioguard.domain.ClinicalReport;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.repository.ClinicalReportRepository;
import ua.ztu.cardioguard.repository.UserRepository;
import ua.ztu.cardioguard.security.UserPrincipal;
import ua.ztu.cardioguard.service.AiDspSoapClient.SoapLlmResult;
import ua.ztu.cardioguard.support.TestFixtures;

class SoapReportServiceTest {

    private PatientService patientService;
    private SessionMetricsAggregator aggregator;
    private AiDspSoapClient soapClient;
    private ClinicalReportRepository reportRepository;
    private UserRepository userRepository;
    private SoapReportService service;
    private User doctor;
    private PatientProfile patient;
    private UserPrincipal principal;

    @BeforeEach
    void setUp() {
        patientService = mock(PatientService.class);
        aggregator = mock(SessionMetricsAggregator.class);
        soapClient = mock(AiDspSoapClient.class);
        reportRepository = mock(ClinicalReportRepository.class);
        userRepository = mock(UserRepository.class);
        service = new SoapReportService(
                patientService,
                aggregator,
                soapClient,
                reportRepository,
                userRepository,
                TestFixtures.properties()
        );
        doctor = TestFixtures.user(UUID.randomUUID(), "doc@test.local", Role.ROLE_DOCTOR);
        patient = TestFixtures.patient(UUID.randomUUID(), doctor, UUID.randomUUID(), 0.70);
        principal = TestFixtures.principal(doctor);
    }

    @Test
    void generateSoap_usesDefaultMinutesAndStripsIdentity() {
        when(patientService.loadOwned(patient.getId(), principal)).thenReturn(patient);
        when(userRepository.findById(doctor.getId())).thenReturn(Optional.of(doctor));
        Map<String, Object> metrics = new LinkedHashMap<>();
        metrics.put("window_count", 10);
        metrics.put("full_name", "SECRET");
        metrics.put("email", "x@y.z");
        when(aggregator.aggregate(eq(patient), eq(30))).thenReturn(metrics);
        when(soapClient.generateSoap(any())).thenReturn(new SoapLlmResult("S\nO\nA\nP", "template"));
        when(reportRepository.save(any(ClinicalReport.class))).thenAnswer(inv -> {
            ClinicalReport report = inv.getArgument(0);
            report.setId(UUID.randomUUID());
            return report;
        });

        var response = service.generateSoap(patient.getId(), null, principal);

        ArgumentCaptor<Map<String, Object>> captor = ArgumentCaptor.forClass(Map.class);
        verify(soapClient).generateSoap(captor.capture());
        assertThat(captor.getValue()).doesNotContainKeys("full_name", "email");
        assertThat(response.llmSource()).isEqualTo("template");
        assertThat(response.soapSummaryText()).contains("S");
    }

    @Test
    void generateSoap_aiFailure_badGateway() {
        when(patientService.loadOwned(patient.getId(), principal)).thenReturn(patient);
        when(userRepository.findById(doctor.getId())).thenReturn(Optional.of(doctor));
        when(aggregator.aggregate(any(), anyInt())).thenReturn(Map.of("window_count", 1));
        when(soapClient.generateSoap(any())).thenThrow(new RuntimeException("ollama down"));

        assertThatThrownBy(() -> service.generateSoap(patient.getId(), 5, principal))
                .isInstanceOf(ResponseStatusException.class)
                .satisfies(ex -> assertThat(((ResponseStatusException) ex).getStatusCode())
                        .isEqualTo(HttpStatus.BAD_GATEWAY));
    }

    @Test
    void getReport_missing_notFound() {
        when(patientService.loadOwned(patient.getId(), principal)).thenReturn(patient);
        when(reportRepository.findByIdAndPatientId(any(), eq(patient.getId())))
                .thenReturn(Optional.empty());

        assertThatThrownBy(() ->
                        service.getReport(patient.getId(), UUID.randomUUID(), principal))
                .isInstanceOf(ResponseStatusException.class)
                .satisfies(ex -> assertThat(((ResponseStatusException) ex).getStatusCode())
                        .isEqualTo(HttpStatus.NOT_FOUND));
    }

    @Test
    void listAndLoadOwnedReport_happyPath() {
        ClinicalReport report = new ClinicalReport();
        report.setId(UUID.randomUUID());
        report.setPatient(patient);
        report.setDoctor(doctor);
        report.setSoapSummaryText("ok");
        report.setSessionMetricsJson(Map.of("llm_source", "ollama"));
        report.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));

        when(patientService.loadOwned(patient.getId(), principal)).thenReturn(patient);
        when(reportRepository.findByPatientIdOrderByCreatedAtDesc(patient.getId()))
                .thenReturn(List.of(report));
        when(reportRepository.findById(report.getId())).thenReturn(Optional.of(report));
        when(reportRepository.findByIdAndPatientId(report.getId(), patient.getId()))
                .thenReturn(Optional.of(report));

        assertThat(service.listForPatient(patient.getId(), principal)).hasSize(1);
        assertThat(service.loadOwnedReport(report.getId(), principal)).isSameAs(report);
        var detail = service.getReport(patient.getId(), report.getId(), principal);
        assertThat(detail.llmSource()).isEqualTo("ollama");
    }

    @Test
    void generateSoap_userMissing_unauthorized() {
        when(patientService.loadOwned(patient.getId(), principal)).thenReturn(patient);
        when(userRepository.findById(doctor.getId())).thenReturn(Optional.empty());

        assertThatThrownBy(() -> service.generateSoap(patient.getId(), 10, principal))
                .isInstanceOf(ResponseStatusException.class)
                .satisfies(ex -> assertThat(((ResponseStatusException) ex).getStatusCode())
                        .isEqualTo(HttpStatus.UNAUTHORIZED));
    }

    @Test
    void getReport_nullMetrics_unknownSource() {
        ClinicalReport report = new ClinicalReport();
        report.setId(UUID.randomUUID());
        report.setPatient(patient);
        report.setDoctor(doctor);
        report.setSoapSummaryText("ok");
        report.setSessionMetricsJson(null);
        report.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));

        when(patientService.loadOwned(patient.getId(), principal)).thenReturn(patient);
        when(reportRepository.findByIdAndPatientId(report.getId(), patient.getId()))
                .thenReturn(Optional.of(report));

        var detail = service.getReport(patient.getId(), report.getId(), principal);
        assertThat(detail.llmSource()).isEqualTo("unknown");
        assertThat(detail.sessionMetrics()).isEmpty();
    }

    @Test
    void loadOwnedReport_missing_notFound() {
        when(reportRepository.findById(any())).thenReturn(Optional.empty());

        assertThatThrownBy(() -> service.loadOwnedReport(UUID.randomUUID(), principal))
                .isInstanceOf(ResponseStatusException.class)
                .satisfies(ex -> assertThat(((ResponseStatusException) ex).getStatusCode())
                        .isEqualTo(HttpStatus.NOT_FOUND));
    }
}
