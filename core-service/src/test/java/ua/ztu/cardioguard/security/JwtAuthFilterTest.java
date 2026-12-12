package ua.ztu.cardioguard.security;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import io.jsonwebtoken.Claims;
import jakarta.servlet.FilterChain;
import java.util.Optional;
import java.util.UUID;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpHeaders;
import org.springframework.mock.web.MockHttpServletRequest;
import org.springframework.mock.web.MockHttpServletResponse;
import org.springframework.security.core.context.SecurityContextHolder;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.repository.UserRepository;
import ua.ztu.cardioguard.support.TestFixtures;

class JwtAuthFilterTest {

    private JwtService jwtService;
    private UserRepository userRepository;
    private JwtAuthFilter filter;
    private FilterChain chain;

    @BeforeEach
    void setUp() {
        jwtService = mock(JwtService.class);
        userRepository = mock(UserRepository.class);
        filter = new JwtAuthFilter(jwtService, userRepository);
        chain = mock(FilterChain.class);
        SecurityContextHolder.clearContext();
    }

    @AfterEach
    void tearDown() {
        SecurityContextHolder.clearContext();
    }

    @Test
    void continuesWithoutAuthWhenHeaderMissing() throws Exception {
        MockHttpServletRequest request = new MockHttpServletRequest();
        MockHttpServletResponse response = new MockHttpServletResponse();

        filter.doFilter(request, response, chain);

        verify(chain).doFilter(request, response);
        assertThat(SecurityContextHolder.getContext().getAuthentication()).isNull();
        verify(jwtService, never()).parse(any());
    }

    @Test
    void acceptsAccessTokenFromQueryParam() throws Exception {
        UUID userId = UUID.randomUUID();
        User user = TestFixtures.user(userId, "doc@test.local", Role.ROLE_DOCTOR);
        Claims claims = mock(Claims.class);
        when(jwtService.parse("tok")).thenReturn(claims);
        when(jwtService.isAccessToken(claims)).thenReturn(true);
        when(jwtService.userId(claims)).thenReturn(userId);
        when(userRepository.findById(userId)).thenReturn(Optional.of(user));

        MockHttpServletRequest request = new MockHttpServletRequest();
        request.setParameter("access_token", "tok");
        MockHttpServletResponse response = new MockHttpServletResponse();

        filter.doFilter(request, response, chain);

        assertThat(SecurityContextHolder.getContext().getAuthentication()).isNotNull();
        verify(chain).doFilter(request, response);
    }

    @Test
    void clearsContextWhenTokenInvalid() throws Exception {
        when(jwtService.parse("bad")).thenThrow(new RuntimeException("boom"));

        MockHttpServletRequest request = new MockHttpServletRequest();
        request.addHeader(HttpHeaders.AUTHORIZATION, "Bearer bad");
        MockHttpServletResponse response = new MockHttpServletResponse();

        filter.doFilter(request, response, chain);

        assertThat(SecurityContextHolder.getContext().getAuthentication()).isNull();
        verify(chain).doFilter(request, response);
    }

    @Test
    void ignoresNonAccessToken() throws Exception {
        Claims claims = mock(Claims.class);
        when(jwtService.parse("refresh")).thenReturn(claims);
        when(jwtService.isAccessToken(claims)).thenReturn(false);

        MockHttpServletRequest request = new MockHttpServletRequest();
        request.addHeader(HttpHeaders.AUTHORIZATION, "Bearer refresh");
        MockHttpServletResponse response = new MockHttpServletResponse();

        filter.doFilter(request, response, chain);

        assertThat(SecurityContextHolder.getContext().getAuthentication()).isNull();
        verify(userRepository, never()).findById(any());
        verify(chain).doFilter(request, response);
    }

    @Test
    void blankQueryToken_andExistingAuth_skipsParse() throws Exception {
        MockHttpServletRequest blank = new MockHttpServletRequest();
        blank.setParameter("access_token", "   ");
        filter.doFilter(blank, new MockHttpServletResponse(), chain);
        verify(jwtService, never()).parse(any());

        User user = TestFixtures.user(UUID.randomUUID(), "d@t.l", Role.ROLE_DOCTOR);
        SecurityContextHolder.getContext().setAuthentication(
                new org.springframework.security.authentication.UsernamePasswordAuthenticationToken(
                        TestFixtures.principal(user), null, TestFixtures.principal(user).getAuthorities()));
        MockHttpServletRequest request = new MockHttpServletRequest();
        request.addHeader(HttpHeaders.AUTHORIZATION, "Bearer ignored");
        filter.doFilter(request, new MockHttpServletResponse(), chain);
        verify(jwtService, never()).parse(any());
    }
}
