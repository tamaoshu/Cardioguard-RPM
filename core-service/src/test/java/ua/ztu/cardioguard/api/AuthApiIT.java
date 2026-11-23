package ua.ztu.cardioguard.api;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.cookie;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.mock.web.MockHttpServletResponse;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.support.AbstractIntegrationTest;

class AuthApiIT extends AbstractIntegrationTest {

    @Test
    void login_success_returnsAccessAndRefreshCookie() throws Exception {
        persistDoctor("login@test.local", "Doctor123!");

        mockMvc.perform(post("/api/auth/login")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"email":"login@test.local","password":"Doctor123!"}
                                """))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.accessToken").isNotEmpty())
                .andExpect(jsonPath("$.tokenType").value("Bearer"))
                .andExpect(jsonPath("$.role").value("ROLE_DOCTOR"))
                .andExpect(jsonPath("$.email").value("login@test.local"))
                .andExpect(cookie().exists("refresh_token"))
                .andExpect(cookie().httpOnly("refresh_token", true));
    }

    @Test
    void login_badCredentials_unauthorized() throws Exception {
        persistDoctor("bad@test.local", "Doctor123!");

        mockMvc.perform(post("/api/auth/login")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"email":"bad@test.local","password":"wrong"}
                                """))
                .andExpect(status().isUnauthorized())
                .andExpect(jsonPath("$.error").value("Invalid credentials"));
    }

    @Test
    void login_validationFailure_badRequest() throws Exception {
        mockMvc.perform(post("/api/auth/login")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"email":"not-an-email","password":""}
                                """))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error").value("Validation failed"))
                .andExpect(jsonPath("$.fields").isMap());
    }

    @Test
    void refresh_rotatesTokens() throws Exception {
        persistDoctor("refresh@test.local", "Doctor123!");
        MockHttpServletResponse loginResponse = mockMvc.perform(post("/api/auth/login")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"email":"refresh@test.local","password":"Doctor123!"}
                                """))
                .andExpect(status().isOk())
                .andReturn()
                .getResponse();

        String refresh = loginResponse.getCookie("refresh_token").getValue();
        assertThat(refresh).isNotBlank();

        mockMvc.perform(post("/api/auth/refresh")
                        .cookie(loginResponse.getCookie("refresh_token")))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.accessToken").isNotEmpty())
                .andExpect(cookie().exists("refresh_token"));
    }

    @Test
    void refresh_withoutCookie_unauthorized() throws Exception {
        mockMvc.perform(post("/api/auth/refresh"))
                .andExpect(status().isUnauthorized());
    }

    @Test
    void logout_requiresAuthAndClearsCookie() throws Exception {
        User doctor = persistDoctor("logout@test.local", "Doctor123!");

        mockMvc.perform(post("/api/auth/logout")
                        .header("Authorization", bearer(doctor)))
                .andExpect(status().isOk())
                .andExpect(cookie().maxAge("refresh_token", 0));
    }

    @Test
    void logout_withoutAuth_forbiddenOrUnauthorized() throws Exception {
        mockMvc.perform(post("/api/auth/logout"))
                .andExpect(result -> assertThat(result.getResponse().getStatus())
                        .isIn(401, 403));
    }
}
