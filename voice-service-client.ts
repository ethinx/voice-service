/**
 * Voice Service Client
 * Handles communication with the voice service API
 *
 * Copy this file to: /workspace/project/src/voice-service-client.ts
 */

import FormData from 'form-data';
import fetch from 'node-fetch';
import fs from 'fs/promises';
import { logger } from './logger.js';

export interface VoiceServiceConfig {
  baseUrl: string; // e.g., 'http://host.docker.internal:8765'
  enabled: boolean;
}

export class VoiceServiceClient {
  private baseUrl: string;
  private enabled: boolean;

  constructor(config: VoiceServiceConfig) {
    this.baseUrl = config.baseUrl.replace(/\/$/, ''); // Remove trailing slash
    this.enabled = config.enabled;
  }

  /**
   * Check if voice service is available
   */
  async isAvailable(): Promise<boolean> {
    if (!this.enabled) return false;

    try {
      const response = await fetch(`${this.baseUrl}/health`, {
        method: 'GET',
        signal: AbortSignal.timeout(3000), // 3 second timeout
      });

      if (!response.ok) return false;

      const data = (await response.json()) as any;
      return data.status === 'healthy';
    } catch (err) {
      logger.debug(
        { err, baseUrl: this.baseUrl },
        'Voice service health check failed',
      );
      return false;
    }
  }

  /**
   * Convert speech to text using Whisper
   * @param audioPath Path to audio file
   * @param language Language code (e.g., 'chinese', 'english')
   * @returns Transcribed text
   */
  async speechToText(
    audioPath: string,
    language = 'chinese',
  ): Promise<string> {
    if (!this.enabled) {
      throw new Error('Voice service is disabled');
    }

    try {
      const fileBuffer = await fs.readFile(audioPath);
      const form = new FormData();
      form.append('audio', fileBuffer, {
        filename: 'voice.ogg',
        contentType: 'audio/ogg',
      });

      const response = await fetch(
        `${this.baseUrl}/stt?language=${language}`,
        {
          method: 'POST',
          body: form,
          headers: form.getHeaders(),
          signal: AbortSignal.timeout(30000), // 30 second timeout
        },
      );

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`STT failed: ${response.status} ${errorText}`);
      }

      const data = (await response.json()) as { text: string; language: string };
      logger.info({ text: data.text }, 'Speech transcribed successfully');
      return data.text;
    } catch (err) {
      logger.error({ err, audioPath }, 'Speech-to-text failed');
      throw err;
    }
  }

  /**
   * Convert text to speech using Qwen3-TTS
   * @param text Text to synthesize
   * @param language Language (e.g., 'Chinese', 'English')
   * @param speaker Speaker name (e.g., 'Vivian', 'Ryan')
   * @returns Audio buffer (WAV format)
   */
  async textToSpeech(
    text: string,
    language = 'Chinese',
    speaker = 'Vivian',
  ): Promise<Buffer> {
    if (!this.enabled) {
      throw new Error('Voice service is disabled');
    }

    try {
      const response = await fetch(`${this.baseUrl}/tts`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, language, speaker }),
        signal: AbortSignal.timeout(60000), // 60 second timeout
      });

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`TTS failed: ${response.status} ${errorText}`);
      }

      const audioBuffer = Buffer.from(await response.arrayBuffer());
      logger.info({ textLength: text.length }, 'Speech generated successfully');
      return audioBuffer;
    } catch (err) {
      logger.error({ err, text: text.substring(0, 50) }, 'Text-to-speech failed');
      throw err;
    }
  }
}
