package ua.ztu.cardioguard.service;

import org.springframework.stereotype.Service;
import ua.ztu.cardioguard.config.CardioguardProperties;
import ua.ztu.cardioguard.repository.PatientProfileRepository;

@Service
public class PiiCryptoService {

    private final PatientProfileRepository patientProfileRepository;
    private final String encryptionKey;

    public PiiCryptoService(
            PatientProfileRepository patientProfileRepository,
            CardioguardProperties properties
    ) {
        this.patientProfileRepository = patientProfileRepository;
        this.encryptionKey = properties.piiEncryptionKey();
    }

    public byte[] encrypt(String plaintext) {
        if (plaintext == null) {
            return null;
        }
        return patientProfileRepository.encrypt(plaintext, encryptionKey);
    }

    public String decrypt(byte[] cipher) {
        if (cipher == null || cipher.length == 0) {
            return null;
        }
        return patientProfileRepository.decrypt(cipher, encryptionKey);
    }
}
