package ua.ztu.cardioguard.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import io.jsonwebtoken.Claims;
import io.jsonwebtoken.Jwts;
import jakarta.servlet.http.Cookie;
import jakarta.servlet.http.HttpServletResponse;
import java.util.Optional;
import java.util.UUID;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.mock.web.MockHttpServletResponse;
import org.springframework.security.crypto.password.PasswordEncoder;
import org.springframework.web.server.ResponseStatusException;
import ua.ztu.cardioguard.config.CardioguardProperties;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.dto.AuthDtos.LoginRequest;
import ua.ztu.cardioguard.dto.AuthDtos.LoginResponse;
import ua.ztu.cardioguard.repository.UserRepository;
import ua.ztu.cardioguard.security.JwtService;
import ua.ztu.cardioguard.support.TestFixtures;

class AuthServiceTest {

    private UserRepository userRepository;
    private PasswordEncoder passwordEncoder;
    private JwtService jwtService;
    private AuthService authService;
    private CardioguardProperties properties;
    private User doctor;

    @BeforeEach
    void setUp() {
        userRepository = mock(UserRepository.class);
        passwordEncoder = mock(PasswordEncoder.class);
        jwtService = mock(JwtService.class);
        properties = TestFixtures.properties();
        authService = new AuthService(userRepository, passwordEncoder, jwtService, properties);
        doctor = TestFixtures.user(UUID.randomUUID(), "doc@test.local", Role.ROLE_DOCTOR);
    }

    @Test
    void login_success_setsRefreshCookieAndReturnsAccess() {
        when(userRepository.findByEmailIgnoreCase("doc@test.local")).thenReturn(Optional.of(doctor));
        when(passwordEncoder.matches("secret", doctor.getPasswordHash())).thenReturn(true);
        when(jwtService.createAccessToken(doctor.getId(), doctor.getEmail(), doctor.getRole()))
                .thenReturn("access-token");
        when(jwtService.createRefreshToken(doctor.getId())).thenReturn("refresh-token");
        MockHttpServletResponse response = new MockHttpServletResponse();

        LoginResponse result = authService.login(
                new LoginRequest("doc@test.local", "secret"), response);

        assertThat(result.accessToken()).isEqualTo("access-token");
        assertThat(result.role()).isEqualTo("ROLE_DOCTOR");
        assertThat(result.expiresInSeconds()).isEqualTo(15 * 60);
        assertThat(response.getHeader(HttpHeaders.SET_COOKIE)).contains("refresh_token=refresh-token");
        assertThat(response.getHeader(HttpHeaders.SET_COOKIE)).contains("HttpOnly");
        assertThat(response.getHeader(HttpHeaders.SET_COOKIE)).contains("Path=/api/auth");
    }

    @Test
    void login_unknownEmail_unauthorized() {
        when(userRepository.findByEmailIgnoreCase("x@y.z")).thenReturn(Optional.empty());
        assertThatThrownBy(() -> authService.login(
                new LoginRequest("x@y.z", "pw"), mock(HttpServletResponse.class)))
                .isInstanceOf(ResponseStatusException.class)
                .extracting(ex -> ((ResponseStatusException) ex).getStatusCode())
                .isEqualTo(HttpStatus.UNAUTHORIZED);
    }

    @Test
    void login_badPassword_unauthorized() {
        when(userRepository.findByEmailIgnoreCase(doctor.getEmail())).thenReturn(Optional.of(doctor));
        when(passwordEncoder.matches(eq("wrong"), any())).thenReturn(false);

        assertThatThrownBy(() -> authService.login(
                new LoginRequest(doctor.getEmail(), "wrong"), mock(HttpServletResponse.class)))
                .isInstanceOf(ResponseStatusException.class)
                .satisfies(ex -> assertThat(((ResponseStatusException) ex).getStatusCode())
                        .isEqualTo(HttpStatus.UNAUTHORIZED));
    }

    @Test
    void refresh_withValidRefresh_issuesNewPair() {
        Claims claims = Jwts.claims().subject(doctor.getId().toString()).add("type", "refresh").build();
        when(jwtService.parse("refresh-old")).thenReturn(claims);
        when(jwtService.isRefreshToken(claims)).thenReturn(true);
        when(jwtService.userId(claims)).thenReturn(doctor.getId());
        when(userRepository.findById(doctor.getId())).thenReturn(Optional.of(doctor));
        when(jwtService.createAccessToken(doctor.getId(), doctor.getEmail(), doctor.getRole()))
                .thenReturn("access-new");
        when(jwtService.createRefreshToken(doctor.getId())).thenReturn("refresh-new");
        MockHttpServletResponse response = new MockHttpServletResponse();

        LoginResponse result = authService.refresh("refresh-old", response);

        assertThat(result.accessToken()).isEqualTo("access-new");
        assertThat(response.getHeader(HttpHeaders.SET_COOKIE)).contains("refresh_token=refresh-new");
    }

    @Test
    void refresh_missingToken_unauthorized() {
        assertThatThrownBy(() -> authService.refresh(null, mock(HttpServletResponse.class)))
                .isInstanceOf(ResponseStatusException.class)
                .satisfies(ex -> assertThat(((ResponseStatusException) ex).getReason())
                        .contains("Missing refresh token"));
    }

    @Test
    void refresh_accessTokenUsed_unauthorized() {
        Claims claims = Jwts.claims().subject(doctor.getId().toString()).add("type", "access").build();
        when(jwtService.parse("access-as-refresh")).thenReturn(claims);
        when(jwtService.isRefreshToken(claims)).thenReturn(false);

        assertThatThrownBy(() -> authService.refresh("access-as-refresh", mock(HttpServletResponse.class)))
                .isInstanceOf(ResponseStatusException.class)
                .satisfies(ex -> assertThat(((ResponseStatusException) ex).getStatusCode())
                        .isEqualTo(HttpStatus.UNAUTHORIZED));
    }

    @Test
    void logout_clearsCookie() {
        MockHttpServletResponse response = new MockHttpServletResponse();
        authService.logout(response);
        assertThat(response.getHeader(HttpHeaders.SET_COOKIE)).contains("Max-Age=0");
        assertThat(response.getHeader(HttpHeaders.SET_COOKIE)).contains("refresh_token=");
    }

    @Test
    void extractCookie_findsNamedValue() {
        Cookie[] cookies = {
                new Cookie("other", "1"),
                new Cookie("refresh_token", "abc")
        };
        assertThat(AuthService.extractCookie(cookies, "refresh_token")).isEqualTo("abc");
        assertThat(AuthService.extractCookie(null, "refresh_token")).isNull();
        assertThat(AuthService.extractCookie(cookies, "missing")).isNull();
    }
}
