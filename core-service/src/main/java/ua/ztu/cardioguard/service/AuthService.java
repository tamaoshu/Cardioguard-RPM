package ua.ztu.cardioguard.service;

import io.jsonwebtoken.Claims;
import jakarta.servlet.http.Cookie;
import jakarta.servlet.http.HttpServletResponse;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseCookie;
import org.springframework.security.crypto.password.PasswordEncoder;
import org.springframework.stereotype.Service;
import org.springframework.web.server.ResponseStatusException;
import ua.ztu.cardioguard.config.CardioguardProperties;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.dto.AuthDtos.LoginRequest;
import ua.ztu.cardioguard.dto.AuthDtos.LoginResponse;
import ua.ztu.cardioguard.repository.UserRepository;
import ua.ztu.cardioguard.security.JwtService;

@Service
public class AuthService {

    private final UserRepository userRepository;
    private final PasswordEncoder passwordEncoder;
    private final JwtService jwtService;
    private final CardioguardProperties properties;

    public AuthService(
            UserRepository userRepository,
            PasswordEncoder passwordEncoder,
            JwtService jwtService,
            CardioguardProperties properties
    ) {
        this.userRepository = userRepository;
        this.passwordEncoder = passwordEncoder;
        this.jwtService = jwtService;
        this.properties = properties;
    }

    public LoginResponse login(LoginRequest request, HttpServletResponse response) {
        User user = userRepository.findByEmailIgnoreCase(request.email())
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Invalid credentials"));
        if (!passwordEncoder.matches(request.password(), user.getPasswordHash())) {
            throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Invalid credentials");
        }
        String access = jwtService.createAccessToken(user.getId(), user.getEmail(), user.getRole());
        String refresh = jwtService.createRefreshToken(user.getId());
        writeRefreshCookie(response, refresh);
        return new LoginResponse(
                access,
                properties.jwt().accessTokenMinutes() * 60,
                "Bearer",
                user.getRole().name(),
                user.getEmail(),
                user.getFullName()
        );
    }

    public LoginResponse refresh(String refreshToken, HttpServletResponse response) {
        if (refreshToken == null || refreshToken.isBlank()) {
            throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Missing refresh token");
        }
        try {
            Claims claims = jwtService.parse(refreshToken);
            if (!jwtService.isRefreshToken(claims)) {
                throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Invalid refresh token");
            }
            User user = userRepository.findById(jwtService.userId(claims))
                    .orElseThrow(() -> new ResponseStatusException(HttpStatus.UNAUTHORIZED, "User not found"));
            String access = jwtService.createAccessToken(user.getId(), user.getEmail(), user.getRole());
            String newRefresh = jwtService.createRefreshToken(user.getId());
            writeRefreshCookie(response, newRefresh);
            return new LoginResponse(
                    access,
                    properties.jwt().accessTokenMinutes() * 60,
                    "Bearer",
                    user.getRole().name(),
                    user.getEmail(),
                    user.getFullName()
            );
        } catch (ResponseStatusException ex) {
            throw ex;
        } catch (Exception ex) {
            throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Invalid refresh token");
        }
    }

    public void logout(HttpServletResponse response) {
        ResponseCookie cookie = ResponseCookie.from(properties.jwt().refreshCookieName(), "")
                .httpOnly(true)
                .secure(false)
                .path("/api/auth")
                .maxAge(0)
                .sameSite("Lax")
                .build();
        response.addHeader(HttpHeaders.SET_COOKIE, cookie.toString());
    }

    private void writeRefreshCookie(HttpServletResponse response, String refreshToken) {
        ResponseCookie cookie = ResponseCookie.from(properties.jwt().refreshCookieName(), refreshToken)
                .httpOnly(true)
                .secure(false)
                .path("/api/auth")
                .maxAge(properties.jwt().refreshTokenHours() * 3600)
                .sameSite("Lax")
                .build();
        response.addHeader(HttpHeaders.SET_COOKIE, cookie.toString());
    }

    public static String extractCookie(Cookie[] cookies, String name) {
        if (cookies == null) {
            return null;
        }
        for (Cookie cookie : cookies) {
            if (name.equals(cookie.getName())) {
                return cookie.getValue();
            }
        }
        return null;
    }
}
