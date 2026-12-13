package ua.ztu.cardioguard.api;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.anyMap;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.header;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.http.MediaType;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.service.AiDspSoapClient;
import ua.ztu.cardioguard.service.AiDspSoapClient.SoapLlmResult;
import ua.ztu.cardioguard.support.AbstractIntegrationTest;

class ClinicalReportApiIT extends AbstractIntegrationTest {

    @MockitoBean
    private AiDspSoapClient aiDspSoapClient;

    @Test
    void generateListGetAndExportPdf() throws Exception {
        User doctor = persistDoctor("reports@test.local", "Doctor123!");
        PatientProfile patient = persistPatient(doctor, "Report Patient", UUID.randomUUID());

        when(aiDspSoapClient.generateSoap(anyMap())).thenReturn(
                new SoapLlmResult("S: none\nO: HR stable\nA: NSR\nP: continue", "mock-llm"));

        String createBody = mockMvc.perform(post("/api/patients/" + patient.getId() + "/reports/soap")
                        .header("Authorization", bearer(doctor))
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"sessionMinutes":30}
                                """))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.soapSummaryText").value("S: none\nO: HR stable\nA: NSR\nP: continue"))
                .andExpect(jsonPath("$.llmSource").value("mock-llm"))
                .andExpect(jsonPath("$.sessionMetrics.telemetry_token")
                        .value(patient.getTelemetryToken().toString()))
                .andReturn()
                .getResponse()
                .getContentAsString();

        assertThat(createBody).doesNotContain("Report Patient");

        String reportId = clinicalReportRepository.findByPatientIdOrderByCreatedAtDesc(patient.getId())
                .getFirst()
                .getId()
                .toString();

        mockMvc.perform(get("/api/patients/" + patient.getId() + "/reports")
                        .header("Authorization", bearer(doctor)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$[0].id").value(reportId));

        mockMvc.perform(get("/api/patients/" + patient.getId() + "/reports/" + reportId)
                        .header("Authorization", bearer(doctor)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.id").value(reportId));

        byte[] pdf = mockMvc.perform(get("/api/reports/" + reportId + "/pdf")
                        .header("Authorization", bearer(doctor)))
                .andExpect(status().isOk())
                .andExpect(header().string("Content-Type", "application/pdf"))
                .andReturn()
                .getResponse()
                .getContentAsByteArray();

        assertThat(pdf.length).isGreaterThan(100);
        assertThat(new String(pdf)).startsWith("%PDF");
        assertThat(new String(pdf)).doesNotContain("Report Patient");
    }

    @Test
    void generateSoap_whenAiDown_badGateway() throws Exception {
        User doctor = persistDoctor("soapfail@test.local", "Doctor123!");
        PatientProfile patient = persistPatient(doctor, "Fail Patient", UUID.randomUUID());
        when(aiDspSoapClient.generateSoap(anyMap())).thenThrow(new RuntimeException("down"));

        mockMvc.perform(post("/api/patients/" + patient.getId() + "/reports/soap")
                        .header("Authorization", bearer(doctor)))
                .andExpect(status().isBadGateway());
    }

    @Test
    void soapGetAndPdf_foreignDoctor_forbidden() throws Exception {
        User owner = persistDoctor("soap-owner@test.local", "Doctor123!");
        User other = persistDoctor("soap-other@test.local", "Doctor123!");
        PatientProfile patient = persistPatient(owner, "Owned Patient", UUID.randomUUID());

        when(aiDspSoapClient.generateSoap(anyMap())).thenReturn(
                new SoapLlmResult("S: x\nO: y\nA: z\nP: w", "mock-llm"));

        mockMvc.perform(post("/api/patients/" + patient.getId() + "/reports/soap")
                        .header("Authorization", bearer(owner))
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"sessionMinutes":30}
                                """))
                .andExpect(status().isOk());

        String reportId = clinicalReportRepository.findByPatientIdOrderByCreatedAtDesc(patient.getId())
                .getFirst()
                .getId()
                .toString();

        // UUID knowledge is not authorization — foreign doctor must get 403.
        mockMvc.perform(post("/api/patients/" + patient.getId() + "/reports/soap")
                        .header("Authorization", bearer(other)))
                .andExpect(status().isForbidden());

        mockMvc.perform(get("/api/patients/" + patient.getId() + "/reports/" + reportId)
                        .header("Authorization", bearer(other)))
                .andExpect(status().isForbidden());

        mockMvc.perform(get("/api/reports/" + reportId + "/pdf")
                        .header("Authorization", bearer(other)))
                .andExpect(status().isForbidden());
    }
}
