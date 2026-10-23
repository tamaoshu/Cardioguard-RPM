package ua.ztu.cardioguard.controller;

import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import jakarta.validation.Valid;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import ua.ztu.cardioguard.config.CardioguardProperties;
import ua.ztu.cardioguard.dto.AuthDtos.LoginRequest;
import ua.ztu.cardioguard.dto.AuthDtos.LoginResponse;
import ua.ztu.cardioguard.service.AuthService;

@RestController
@RequestMapping("/api/auth")
public class AuthController {

    private final AuthService authService;
    private final CardioguardProperties properties;

    public AuthController(AuthService authService, CardioguardProperties properties) {
        this.authService = authService;
        this.properties = properties;
    }

    @PostMapping("/login")
    public LoginResponse login(
            @Valid @RequestBody LoginRequest request,
            HttpServletResponse response
    ) {
        return authService.login(request, response);
    }

    @PostMapping("/refresh")
    public LoginResponse refresh(HttpServletRequest request, HttpServletResponse response) {
        String refresh = AuthService.extractCookie(
                request.getCookies(), properties.jwt().refreshCookieName());
        return authService.refresh(refresh, response);
    }

    @PostMapping("/logout")
    public void logout(HttpServletResponse response) {
        authService.logout(response);
    }
}
