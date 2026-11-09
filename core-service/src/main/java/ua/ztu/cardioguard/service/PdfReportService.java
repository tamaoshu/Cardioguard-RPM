package ua.ztu.cardioguard.service;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.lowagie.text.Document;
import com.lowagie.text.DocumentException;
import com.lowagie.text.Font;
import com.lowagie.text.FontFactory;
import com.lowagie.text.PageSize;
import com.lowagie.text.Paragraph;
import com.lowagie.text.pdf.BaseFont;
import com.lowagie.text.pdf.PdfWriter;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.ZoneOffset;
import java.time.format.DateTimeFormatter;
import java.util.Map;
import java.util.UUID;
import org.springframework.core.io.ClassPathResource;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;
import ua.ztu.cardioguard.domain.ClinicalReport;
import ua.ztu.cardioguard.security.Auditable;
import ua.ztu.cardioguard.security.UserPrincipal;

@Service
public class PdfReportService {

    private static final DateTimeFormatter TS =
            DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss 'UTC'").withZone(ZoneOffset.UTC);

    private final SoapReportService soapReportService;
    private final ObjectMapper objectMapper;
    private final Font titleFont;
    private final Font headingFont;
    private final Font bodyFont;
    private final Font monoFont;

    public PdfReportService(SoapReportService soapReportService, ObjectMapper objectMapper) {
        this.soapReportService = soapReportService;
        this.objectMapper = objectMapper;
        BaseFont base = loadUnicodeBaseFont();
        this.titleFont = new Font(base, 16, Font.BOLD);
        this.headingFont = new Font(base, 12, Font.BOLD);
        this.bodyFont = new Font(base, 11, Font.NORMAL);
        this.monoFont = new Font(base, 9, Font.NORMAL);
    }

    @Transactional(readOnly = true)
    @Auditable(action = "EXPORT_PDF", targetParam = "reportId")
    public byte[] exportPdf(UUID reportId, UserPrincipal principal) {
        ClinicalReport report = soapReportService.loadOwnedReport(reportId, principal);
        try {
            return render(report);
        } catch (DocumentException ex) {
            throw new ResponseStatusException(HttpStatus.INTERNAL_SERVER_ERROR, "PDF render failed");
        }
    }

    private byte[] render(ClinicalReport report) throws DocumentException {
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        Document document = new Document(PageSize.A4, 48, 48, 48, 48);
        PdfWriter.getInstance(document, baos);
        document.open();

        document.add(new Paragraph("CardioGuard-RPM — клінічний звіт", titleFont));
        document.add(new Paragraph(" "));
        document.add(new Paragraph("Ідентифікатор звіту: " + report.getId(), monoFont));
        document.add(new Paragraph(
                "Ідентифікатор пацієнта (внутрішній UUID): " + report.getPatient().getId(),
                monoFont
        ));
        document.add(new Paragraph(
                "Створено: " + TS.format(report.getCreatedAt().toInstant()),
                monoFont
        ));
        document.add(new Paragraph(
                "Примітка: ПІБ пацієнта навмисно не включено до PDF (політика деідентифікації).",
                monoFont
        ));
        document.add(new Paragraph(" "));

        document.add(new Paragraph("Метрики сесії", headingFont));
        Map<String, Object> metrics = parseMetrics(report.getSessionMetricsJson());
        for (Map.Entry<String, Object> entry : metrics.entrySet()) {
            if ("telemetry_token".equals(entry.getKey())) {
                continue;
            }
            document.add(new Paragraph(
                    "• " + entry.getKey() + ": " + String.valueOf(entry.getValue()),
                    bodyFont
            ));
        }
        document.add(new Paragraph(" "));

        document.add(new Paragraph("SOAP-висновок", headingFont));
        for (String line : report.getSoapSummaryText().split("\\R")) {
            document.add(new Paragraph(line.isBlank() ? " " : line, bodyFont));
        }

        document.add(new Paragraph(" "));
        document.add(new Paragraph(
                "Документ згенеровано автоматично системою CardioGuard-RPM. "
                        + "Не замінює клінічне рішення лікаря.",
                monoFont
        ));

        document.close();
        return baos.toByteArray();
    }

    private static BaseFont loadUnicodeBaseFont() {
        try {
            ClassPathResource resource = new ClassPathResource("fonts/ReportSans.ttf");
            if (resource.exists()) {
                Path tmp = Files.createTempFile("cardioguard-font-", ".ttf");
                try (InputStream in = resource.getInputStream()) {
                    Files.copy(in, tmp, StandardCopyOption.REPLACE_EXISTING);
                }
                tmp.toFile().deleteOnExit();
                return BaseFont.createFont(tmp.toAbsolutePath().toString(), BaseFont.IDENTITY_H, BaseFont.EMBEDDED);
            }
        } catch (Exception ignored) {

        }
        try {
            return BaseFont.createFont(BaseFont.HELVETICA, BaseFont.WINANSI, BaseFont.NOT_EMBEDDED);
        } catch (Exception ex) {
            return FontFactory.getFont(FontFactory.HELVETICA).getBaseFont();
        }
    }

    private Map<String, Object> parseMetrics(String json) {
        try {
            return objectMapper.readValue(json, new TypeReference<>() {
            });
        } catch (Exception ex) {
            return Map.of();
        }
    }
}
