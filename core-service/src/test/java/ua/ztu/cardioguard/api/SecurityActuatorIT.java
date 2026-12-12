package ua.ztu.cardioguard.api;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.options;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.header;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import org.junit.jupiter.api.Test;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.support.AbstractIntegrationTest;

class SecurityActuatorIT extends AbstractIntegrationTest {

    @Test
    void healthAndInfo_arePublic() throws Exception {
        mockMvc.perform(get("/actuator/health"))
                .andExpect(status().isOk());
        mockMvc.perform(get("/actuator/info"))
                .andExpect(status().isOk());
    }

    @Test
    void protectedEndpoint_rejectsInvalidBearer() throws Exception {
        mockMvc.perform(get("/api/patients")
                        .header("Authorization", "Bearer not-a-jwt"))
                .andExpect(result -> assertThat(result.getResponse().getStatus()).isIn(401, 403));
    }

    @Test
    void wsHandshake_withoutToken_isRejected() throws Exception {
        // /ws/** is no longer permitAll; JWT required (query access_token or Bearer).
        mockMvc.perform(get("/ws"))
                .andExpect(result -> assertThat(result.getResponse().getStatus()).isIn(401, 403));
    }

    @Test
    void protectedEndpoint_rejectsRefreshTokenAsAccess() throws Exception {
        User doctor = persistDoctor("sec@test.local", "Doctor123!");
        String refresh = jwtService.createRefreshToken(doctor.getId());

        mockMvc.perform(get("/api/patients")
                        .header("Authorization", "Bearer " + refresh))
                .andExpect(result -> assertThat(result.getResponse().getStatus()).isIn(401, 403));
    }

    @Test
    void corsPreflight_allowsConfiguredOrigin() throws Exception {
        mockMvc.perform(options("/api/patients")
                        .header("Origin", "http://localhost:5173")
                        .header("Access-Control-Request-Method", "GET"))
                .andExpect(status().isOk())
                .andExpect(header().string("Access-Control-Allow-Origin", "http://localhost:5173"));
    }
}
