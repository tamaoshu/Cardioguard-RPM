package ua.ztu.cardioguard.controller;

import java.util.List;
import java.util.UUID;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import ua.ztu.cardioguard.dto.ReportDtos.ReportResponse;
import ua.ztu.cardioguard.dto.ReportDtos.ReportSummary;
import ua.ztu.cardioguard.dto.ReportDtos.SoapGenerateRequest;
import ua.ztu.cardioguard.security.UserPrincipal;
import ua.ztu.cardioguard.service.PdfReportService;
import ua.ztu.cardioguard.service.SoapReportService;

@RestController
@RequestMapping("/api")
public class ClinicalReportController {

    private final SoapReportService soapReportService;
    private final PdfReportService pdfReportService;

    public ClinicalReportController(
            SoapReportService soapReportService,
            PdfReportService pdfReportService
    ) {
        this.soapReportService = soapReportService;
        this.pdfReportService = pdfReportService;
    }

    @PostMapping("/patients/{patientId}/reports/soap")
    public ReportResponse generateSoap(
            @PathVariable UUID patientId,
            @RequestBody(required = false) SoapGenerateRequest body,
            @AuthenticationPrincipal UserPrincipal principal
    ) {
        Integer minutes = body == null ? null : body.sessionMinutes();
        return soapReportService.generateSoap(patientId, minutes, principal);
    }

    @GetMapping("/patients/{patientId}/reports")
    public List<ReportSummary> list(
            @PathVariable UUID patientId,
            @AuthenticationPrincipal UserPrincipal principal
    ) {
        return soapReportService.listForPatient(patientId, principal);
    }

    @GetMapping("/patients/{patientId}/reports/{reportId}")
    public ReportResponse get(
            @PathVariable UUID patientId,
            @PathVariable UUID reportId,
            @AuthenticationPrincipal UserPrincipal principal
    ) {
        return soapReportService.getReport(patientId, reportId, principal);
    }

    @GetMapping("/reports/{reportId}/pdf")
    public ResponseEntity<byte[]> exportPdf(
            @PathVariable UUID reportId,
            @AuthenticationPrincipal UserPrincipal principal
    ) {
        byte[] pdf = pdfReportService.exportPdf(reportId, principal);
        return ResponseEntity.ok()
                .header(HttpHeaders.CONTENT_DISPOSITION, "attachment; filename=\"cardioguard-report-"
                        + reportId + ".pdf\"")
                .contentType(MediaType.APPLICATION_PDF)
                .body(pdf);
    }
}
