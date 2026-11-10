package ua.ztu.cardioguard.service;

import java.util.Map;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpMethod;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestTemplate;
import ua.ztu.cardioguard.config.CardioguardProperties;

@Service
public class AiDspSoapClient {

    private static final Logger log = LoggerFactory.getLogger(AiDspSoapClient.class);

    private final RestTemplate restTemplate;
    private final CardioguardProperties properties;

    public AiDspSoapClient(RestTemplate restTemplate, CardioguardProperties properties) {
        this.restTemplate = restTemplate;
        this.properties = properties;
    }

    public SoapLlmResult generateSoap(Map<String, Object> sessionMetrics) {
        String base = properties.aiDsp().baseUrl().replaceAll("/$", "");
        String url = base + "/llm/soap";
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);
        Map<String, Object> body = Map.of("session_metrics", sessionMetrics);
        try {
            ResponseEntity<Map<String, Object>> response = restTemplate.exchange(
                    url,
                    HttpMethod.POST,
                    new HttpEntity<>(body, headers),
                    new ParameterizedTypeReference<>() {
                    }
            );
            Map<String, Object> payload = response.getBody();
            if (payload == null || payload.get("soap_summary_text") == null) {
                throw new IllegalStateException("Empty SOAP response from ai-dsp-service");
            }
            String text = String.valueOf(payload.get("soap_summary_text"));
            String source = payload.get("source") == null
                    ? "unknown"
                    : String.valueOf(payload.get("source"));
            return new SoapLlmResult(text, source);
        } catch (Exception ex) {
            log.warn("ai-dsp SOAP call failed: {}", ex.toString());
            throw ex;
        }
    }

    public record SoapLlmResult(String soapSummaryText, String source) {
    }
}
