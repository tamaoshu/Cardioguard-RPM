package ua.ztu.cardioguard.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import java.util.Map;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpMethod;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.client.RestClientException;
import org.springframework.web.client.RestTemplate;
import ua.ztu.cardioguard.support.TestFixtures;

class AiDspSoapClientTest {

    private RestTemplate restTemplate;
    private AiDspSoapClient client;

    @BeforeEach
    void setUp() {
        restTemplate = mock(RestTemplate.class);
        client = new AiDspSoapClient(restTemplate, TestFixtures.properties());
    }

    @Test
    void generateSoap_returnsTextAndSource() {
        when(restTemplate.exchange(
                eq("http://127.0.0.1:9/llm/soap"),
                eq(HttpMethod.POST),
                any(HttpEntity.class),
                any(ParameterizedTypeReference.class)
        )).thenReturn(new ResponseEntity<>(
                Map.of("soap_summary_text", "S: ok", "source", "llm"),
                HttpStatus.OK
        ));

        AiDspSoapClient.SoapLlmResult result = client.generateSoap(Map.of("hr_bpm_mean", 70));

        assertThat(result.soapSummaryText()).isEqualTo("S: ok");
        assertThat(result.source()).isEqualTo("llm");
    }

    @Test
    void generateSoap_defaultsSourceWhenMissing() {
        when(restTemplate.exchange(
                any(String.class),
                eq(HttpMethod.POST),
                any(HttpEntity.class),
                any(ParameterizedTypeReference.class)
        )).thenReturn(new ResponseEntity<>(
                Map.of("soap_summary_text", "fallback"),
                HttpStatus.OK
        ));

        AiDspSoapClient.SoapLlmResult result = client.generateSoap(Map.of());

        assertThat(result.source()).isEqualTo("unknown");
    }

    @Test
    void generateSoap_rejectsEmptyPayload() {
        when(restTemplate.exchange(
                any(String.class),
                eq(HttpMethod.POST),
                any(HttpEntity.class),
                any(ParameterizedTypeReference.class)
        )).thenReturn(new ResponseEntity<>(Map.of("source", "llm"), HttpStatus.OK));

        assertThatThrownBy(() -> client.generateSoap(Map.of()))
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("Empty SOAP");
    }

    @Test
    void generateSoap_rethrowsTransportErrors() {
        when(restTemplate.exchange(
                any(String.class),
                eq(HttpMethod.POST),
                any(HttpEntity.class),
                any(ParameterizedTypeReference.class)
        )).thenThrow(new RestClientException("timeout"));

        assertThatThrownBy(() -> client.generateSoap(Map.of()))
                .isInstanceOf(RestClientException.class)
                .hasMessageContaining("timeout");
    }
}
