package ua.ztu.cardioguard.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import java.nio.charset.StandardCharsets;
import java.util.UUID;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import ua.ztu.cardioguard.domain.ClinicalReport;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.security.UserPrincipal;
import ua.ztu.cardioguard.support.TestFixtures;

class PdfReportServiceTest {

    private SoapReportService soapReportService;
    private PdfReportService pdfReportService;
    private User doctor;
    private PatientProfile patient;
    private UserPrincipal principal;

    @BeforeEach
    void setUp() {
        soapReportService = mock(SoapReportService.class);
        pdfReportService = new PdfReportService(soapReportService);
        doctor = TestFixtures.user(UUID.randomUUID(), "doc@test.local", Role.ROLE_DOCTOR);
        patient = TestFixtures.patient(UUID.randomUUID(), doctor, UUID.randomUUID(), 0.70);
        principal = TestFixtures.principal(doctor);
    }

    @Test
    void exportPdf_returnsPdfBytesWithoutPatientName() {
        ClinicalReport report = TestFixtures.report(UUID.randomUUID(), patient, doctor);
        when(soapReportService.loadOwnedReport(report.getId(), principal)).thenReturn(report);

        byte[] pdf = pdfReportService.exportPdf(report.getId(), principal);
        String asText = new String(pdf, StandardCharsets.ISO_8859_1);

        assertThat(pdf.length).isGreaterThan(100);
        assertThat(asText).startsWith("%PDF");
        assertThat(asText).doesNotContain("Secret Patient Name");
        assertThat(asText).contains("%EOF");
    }

    @Test
    void exportPdf_omitsPatientPiiEvenWhenPresentOnEntity() {
        ClinicalReport report = TestFixtures.report(UUID.randomUUID(), patient, doctor);
        report.setSoapSummaryText("S: asymptomatic\nO: HR 70\nA: NSR\nP: observe");
        when(soapReportService.loadOwnedReport(report.getId(), principal)).thenReturn(report);

        byte[] pdf = pdfReportService.exportPdf(report.getId(), principal);
        String asText = new String(pdf, StandardCharsets.ISO_8859_1);

        assertThat(asText).startsWith("%PDF");
        assertThat(asText).doesNotContain("full_name");
        assertThat(asText).doesNotContain("medical_history");
        assertThat(asText).doesNotContain(doctor.getEmail());
    }

    @Test
    void exportPdf_nullMetricsAndBlankSoapLines_skipsTelemetryToken() {
        ClinicalReport report = TestFixtures.report(UUID.randomUUID(), patient, doctor);
        report.setSessionMetricsJson(null);
        report.setSoapSummaryText("line1\n\nline3");
        when(soapReportService.loadOwnedReport(report.getId(), principal)).thenReturn(report);

        byte[] pdfNullMetrics = pdfReportService.exportPdf(report.getId(), principal);
        assertThat(new String(pdfNullMetrics, StandardCharsets.ISO_8859_1)).startsWith("%PDF");

        report.setSessionMetricsJson(java.util.Map.of(
                "telemetry_token", "secret-token-xyz",
                "window_count", 3
        ));
        when(soapReportService.loadOwnedReport(report.getId(), principal)).thenReturn(report);
        byte[] pdfWithToken = pdfReportService.exportPdf(report.getId(), principal);
        String asText = new String(pdfWithToken, StandardCharsets.ISO_8859_1);
        assertThat(asText).startsWith("%PDF");
        assertThat(asText).doesNotContain("secret-token-xyz");
        assertThat(pdfWithToken.length).isGreaterThan(100);
    }
}
