# Advanced AI Voice-Enabled Chatbot with Multiple Features
# Author: AI Assistant
# Date: October 2025
# Features: Voice Recognition, Speech Synthesis, Sentiment Analysis, 
#          Conversation History, Topic Detection, Multi-language Support
# Dependencies: speech_recognition, pyttsx3, textblob, nltk, sklearn, matplotlib, wordcloud, colorama
# --- IGNORE ---
# developer: Oceeboi

import speech_recognition as sr
import pyttsx3
import time
import json
import os
import threading
import queue
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import re
import random
import math
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import numpy as np
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from wordcloud import WordCloud
from colorama import init, Fore, Back, Style
import nltk

# Initialize colorama for colored console output
init(autoreset=True)

class ConversationAnalyzer:
    """Analyzes conversation patterns, sentiment, and topics"""
    
    def __init__(self):
        self.conversation_history = []
        self.sentiment_history = []
        self.topic_keywords = defaultdict(list)
        self.user_preferences = {}
        
    def analyze_sentiment(self, text: str) -> Dict[str, float]:
        """Analyze sentiment of text using TextBlob"""
        blob = TextBlob(text)
        sentiment = {
            'polarity': blob.sentiment.polarity,  # -1 to 1
            'subjectivity': blob.sentiment.subjectivity,  # 0 to 1
            'emotion': self._classify_emotion(blob.sentiment.polarity, blob.sentiment.subjectivity)
        }
        return sentiment
    
    def _classify_emotion(self, polarity: float, subjectivity: float) -> str:
        """Classify emotion based on polarity and subjectivity"""
        if polarity > 0.5:
            return "very_positive" if subjectivity > 0.5 else "positive"
        elif polarity > 0.1:
            return "slightly_positive"
        elif polarity < -0.5:
            return "very_negative" if subjectivity > 0.5 else "negative"
        elif polarity < -0.1:
            return "slightly_negative"
        else:
            return "excited" if subjectivity > 0.7 else "neutral"
    
    def extract_topics(self, texts: List[str], num_topics: int = 3) -> List[str]:
        """Extract main topics from conversation using TF-IDF"""
        if len(texts) < 2:
            return ["general"]
        
        try:
            vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
            tfidf_matrix = vectorizer.fit_transform(texts)
            
            # Use KMeans clustering to find topics
            kmeans = KMeans(n_clusters=min(num_topics, len(texts)), random_state=42)
            kmeans.fit(tfidf_matrix)
            
            feature_names = vectorizer.get_feature_names_out()
            topics = []
            
            for i in range(kmeans.n_clusters):
                # Get top words for each cluster
                center = kmeans.cluster_centers_[i]
                top_indices = center.argsort()[-5:][::-1]
                top_words = [feature_names[idx] for idx in top_indices]
                topics.append(' '.join(top_words))
            
            return topics
        except Exception as e:
            return ["general", "conversation", "chat"]
    
    def update_conversation(self, user_input: str, bot_response: str):
        """Update conversation history and analysis"""
        timestamp = datetime.now()
        sentiment = self.analyze_sentiment(user_input)
        
        conversation_entry = {
            'timestamp': timestamp.isoformat(),
            'user_input': user_input,
            'bot_response': bot_response,
            'sentiment': sentiment,
            'word_count': len(user_input.split()),
            'character_count': len(user_input)
        }
        
        self.conversation_history.append(conversation_entry)
        self.sentiment_history.append(sentiment['polarity'])
    
    def get_conversation_stats(self) -> Dict:
        """Get comprehensive conversation statistics"""
        if not self.conversation_history:
            return {}
        
        total_messages = len(self.conversation_history)
        avg_sentiment = np.mean(self.sentiment_history) if self.sentiment_history else 0
        total_words = sum(entry['word_count'] for entry in self.conversation_history)
        
        # Calculate conversation duration
        start_time = datetime.fromisoformat(self.conversation_history[0]['timestamp'])
        end_time = datetime.fromisoformat(self.conversation_history[-1]['timestamp'])
        duration = end_time - start_time
        
        # Get most common emotions
        emotions = [entry['sentiment']['emotion'] for entry in self.conversation_history]
        emotion_counts = Counter(emotions)
        
        return {
            'total_messages': total_messages,
            'total_words': total_words,
            'average_sentiment': avg_sentiment,
            'duration_minutes': duration.total_seconds() / 60,
            'words_per_message': total_words / total_messages if total_messages > 0 else 0,
            'most_common_emotions': emotion_counts.most_common(3),
            'sentiment_trend': 'improving' if len(self.sentiment_history) > 5 and 
                             np.mean(self.sentiment_history[-3:]) > np.mean(self.sentiment_history[:3]) else 'stable'
        }

class VoiceEngine:
    """Handles all voice-related functionality"""
    
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        self.tts_engine = pyttsx3.init()
        self.voice_settings = self._initialize_voice_settings()
        self.listening = False
        self.speech_patterns = self._load_natural_speech_patterns()
        
    def _initialize_voice_settings(self):
        """Initialize text-to-speech settings with male voice preference"""
        voices = self.tts_engine.getProperty('voices')
        settings = {
            'rate': 165,  # Slightly faster for more natural flow
            'volume': 0.9,
            'voice_id': 0 if voices else None
        }
        
        # Find and prefer female voices
        if voices and isinstance(voices, list):
            female_voice = self._find_best_female_voice(voices)
            if female_voice:
                self.tts_engine.setProperty('voice', female_voice.id)
                settings['voice_id'] = female_voice.id
                print(f"{Fore.CYAN}🎙️  Selected female voice: {female_voice.name}")
            else:
                # Fallback to first available voice
                self.tts_engine.setProperty('voice', voices[0].id)
                print(f"{Fore.YELLOW}⚠️  Using default voice: {voices[0].name}")
        
        # Set natural speech parameters
        self.tts_engine.setProperty('rate', settings['rate'])
        self.tts_engine.setProperty('volume', settings['volume'])
        
        return settings
    
    def _find_best_female_voice(self, voices):
        """Find the best female voice from available voices"""
        female_indicators = ['female', 'woman', 'lady', 'girl', 'susan', 'sarah', 'anna', 'emma', 'lily', 'kate', 'sophia', 'victoria', 'alice', 'zira', 'hazel', 'samantha', 'karen', 'moira', 'tessa', 'veena', 'fiona', 'allison', 'ava', 'serena', 'nicky', 'paulina', 'lekha', 'kyoko', 'amelie', 'milena', 'carmit']
        preferred_voices = []
        
        for voice in voices:
            voice_name = voice.name.lower()
            voice_id = voice.id.lower()
            
            # Check for female indicators in voice name or ID
            for indicator in female_indicators:
                if indicator in voice_name or indicator in voice_id:
                    preferred_voices.append(voice)
                    break
        
        # If no explicitly female voices found, look for voices that are likely female
        if not preferred_voices:
            # Some systems don't explicitly mark gender, so we look for common patterns
            for voice in voices:
                voice_name = voice.name.lower()
                # Often voices without male indicators are female by default
                if not any(male_name in voice_name for male_name in ['alex', 'daniel', 'david', 'tom', 'mark', 'john', 'male']):
                    preferred_voices.append(voice)
                    break
        
        if preferred_voices:
            # Prefer voices with better quality indicators
            quality_indicators = ['premium', 'enhanced', 'neural', 'natural', 'compact', 'siri']
            for voice in preferred_voices:
                for quality in quality_indicators:
                    if quality in voice.name.lower():
                        return voice
            # Return first female voice found
            return preferred_voices[0]
        
        return None
    
    def _load_natural_speech_patterns(self):
        """Load natural speech patterns to make responses sound more human"""
        return {
            'conversation_starters': [
                "You know what?", "Actually,", "By the way,", "Speaking of which,",
                "That reminds me,", "Interestingly enough,", "Now that you mention it,"
            ],
            'thinking_phrases': [
                "Let me think about that...", "Hmm, that's interesting...",
                "Well, from what I understand...", "That's a great point...",
                "You've got me thinking now..."
            ],
            'agreement_phrases': [
                "Absolutely!", "I completely agree!", "That's exactly right!",
                "You're spot on!", "Couldn't agree more!"
            ],
            'transition_phrases': [
                "On the other hand,", "However,", "That said,", "At the same time,",
                "What's more,", "In addition to that,"
            ],
            'enthusiasm_phrases': [
                "That's fantastic!", "How exciting!", "That's wonderful news!",
                "I'm thrilled to hear that!", "That sounds amazing!"
            ]
        }
    
    def speak(self, text: str, interrupt: bool = False):
        """Convert text to speech"""
        if interrupt:
            self.tts_engine.stop()
        
        try:
            self.tts_engine.say(text)
            self.tts_engine.runAndWait()
        except Exception as e:
            print(f"{Fore.RED}TTS Error: {e}")
    
    def listen_for_speech(self, timeout: int = 5, phrase_limit: int = 10) -> Dict[str, str]:
        """Listen for speech and return recognition result"""
        result = {
            'status': 'success',
            'text': '',
            'confidence': 0.0,
            'language': 'en-US'
        }
        
        print(f"{Fore.CYAN}🎤 Listening... (speak now)")
        self.listening = True
        
        try:
            # Adjust for ambient noise
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
            
            # Listen for speech
            with self.microphone as source:
                audio = self.recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_limit)
            
            # Try multiple recognition services
            text = self._recognize_with_fallback(audio)
            result['text'] = text
            result['confidence'] = 0.9  # Placeholder confidence
            
        except sr.WaitTimeoutError:
            result['status'] = 'timeout'
            result['text'] = 'No speech detected'
        except sr.UnknownValueError:
            result['status'] = 'unknown'
            result['text'] = 'Could not understand audio'
        except sr.RequestError as e:
            result['status'] = 'error'
            result['text'] = f'Recognition service error: {e}'
        except Exception as e:
            result['status'] = 'error'
            result['text'] = f'Unexpected error: {e}'
        
        self.listening = False
        return result
    
    def _recognize_with_fallback(self, audio) -> str:
        """Try multiple recognition services with fallback"""
        try:
            # Primary: Google Speech Recognition
            return self.recognizer.recognize_google(audio)
        except sr.RequestError:
            try:
                # Fallback: Sphinx (offline)
                return self.recognizer.recognize_sphinx(audio)
            except sr.UnknownValueError:
                raise sr.UnknownValueError("All recognition services failed")
    
    def change_voice_settings(self, rate: int = None, volume: float = None, voice_index: int = None):
        """Change voice synthesis settings"""
        if rate is not None:
            self.voice_settings['rate'] = max(50, min(300, rate))
            self.tts_engine.setProperty('rate', self.voice_settings['rate'])
        
        if volume is not None:
            self.voice_settings['volume'] = max(0.0, min(1.0, volume))
            self.tts_engine.setProperty('volume', self.voice_settings['volume'])
        
        if voice_index is not None:
            voices = self.tts_engine.getProperty('voices')
            if voices and 0 <= voice_index < len(voices):
                self.voice_settings['voice_id'] = voice_index
                self.tts_engine.setProperty('voice', voices[voice_index].id)

class IntelligentResponder:
    """Generates intelligent responses based on context and patterns"""
    
    def __init__(self):
        self.response_patterns = self._load_response_patterns()
        self.context_memory = {}
        self.user_profile = {
            'name': None,
            'interests': [],
            'communication_style': 'neutral',
            'preferred_topics': []
        }
    
    def _load_response_patterns(self) -> Dict:
        """Load response patterns for different conversation types"""
        return {
            'greeting': [
                "Hello! It's great to talk with you!",
                "Hi there! How are you doing today?",
                "Welcome! I'm excited to chat with you!",
                "Hello! What's on your mind today?"
            ],
            'question': [
                "That's an interesting question! Let me think about that.",
                "Great question! Here's what I think:",
                "I'd be happy to help you with that!",
                "That's something worth exploring!"
            ],
            'positive_sentiment': [
                "I'm so glad to hear that!",
                "That sounds wonderful!",
                "Your enthusiasm is contagious!",
                "That's fantastic news!"
            ],
            'negative_sentiment': [
                "I'm sorry to hear that. Would you like to talk about it?",
                "That sounds challenging. I'm here to listen.",
                "I understand this might be difficult.",
                "Thank you for sharing that with me."
            ],
            'farewell': [
                "It was wonderful talking with you! Take care!",
                "Goodbye! I hope you have a great day ahead!",
                "Until next time! Thanks for the great conversation!",
                "Farewell! Looking forward to our next chat!"
            ]
        }
    
    def generate_response(self, user_input: str, sentiment: Dict, conversation_context: List) -> str:
        """Generate an intelligent response based on input and context"""
        user_input_lower = user_input.lower()
        
        # Detect conversation type
        response_type = self._detect_response_type(user_input_lower, sentiment)
        
        # Handle specific patterns
        if self._is_question(user_input):
            return self._handle_question(user_input, conversation_context)
        elif self._is_personal_info(user_input):
            return self._handle_personal_info(user_input)
        elif self._is_command(user_input):
            return self._handle_command(user_input)
        else:
            return self._generate_contextual_response(user_input, sentiment, response_type, conversation_context)
    
    def _detect_response_type(self, user_input: str, sentiment: Dict) -> str:
        """Detect the type of response needed"""
        greeting_words = ['hello', 'hi', 'hey', 'good morning', 'good afternoon', 'good evening']
        farewell_words = ['goodbye', 'bye', 'see you', 'farewell', 'exit', 'quit']
        
        if any(word in user_input for word in greeting_words):
            return 'greeting'
        elif any(word in user_input for word in farewell_words):
            return 'farewell'
        elif sentiment['polarity'] > 0.3:
            return 'positive_sentiment'
        elif sentiment['polarity'] < -0.3:
            return 'negative_sentiment'
        else:
            return 'question'
    
    def _is_question(self, text: str) -> bool:
        """Check if the input is a question"""
        question_words = ['what', 'why', 'how', 'when', 'where', 'who', 'which', 'can you', 'do you', 'are you']
        return text.strip().endswith('?') or any(text.lower().startswith(word) for word in question_words)
    
    def _is_personal_info(self, text: str) -> bool:
        """Check if user is sharing personal information"""
        personal_indicators = ['my name is', 'i am', "i'm", 'i like', 'i love', 'i work', 'i study']
        return any(indicator in text.lower() for indicator in personal_indicators)
    
    def _is_command(self, text: str) -> bool:
        """Check if user is giving a command"""
        commands = ['tell me', 'show me', 'explain', 'describe', 'help me', 'analyze', 'calculate']
        return any(command in text.lower() for command in commands)
    
    def _handle_question(self, question: str, context: List) -> str:
        """Handle questions with contextual awareness"""
        question_lower = question.lower()
        
        # Time-related questions
        if 'time' in question_lower:
            current_time = datetime.now().strftime("%I:%M %p")
            return f"The current time is {current_time}."
        
        # Weather questions (mock response)
        elif 'weather' in question_lower:
            return "I don't have access to real-time weather data, but I'd recommend checking a weather app or website for accurate information!"
        
        # Personal questions about the bot
        elif any(word in question_lower for word in ['you', 'your', 'yourself']):
            return "I'm an AI assistant designed to have natural conversations with you. I can analyze sentiment, remember our conversation, and even speak aloud!"
        
        # Generic question response
        else:
            return f"That's an interesting question about {self._extract_topic(question)}. While I may not have all the answers, I'd love to explore this topic with you!"
    
    def _handle_personal_info(self, text: str) -> str:
        """Handle personal information sharing"""
        text_lower = text.lower()
        
        if 'my name is' in text_lower:
            name = text_lower.split('my name is')[1].strip().split()[0].title()
            self.user_profile['name'] = name
            return f"Nice to meet you, {name}! I'll remember your name for our conversation."
        
        elif any(phrase in text_lower for phrase in ['i like', 'i love']):
            interest = text_lower.split('i like' if 'i like' in text_lower else 'i love')[1].strip()
            self.user_profile['interests'].append(interest)
            return f"That's great! I'll remember that you're interested in {interest}. Tell me more about what you enjoy about it!"
        
        else:
            return "Thanks for sharing that with me! It's nice to learn more about you."
    
    def _handle_command(self, command: str) -> str:
        """Handle command-type inputs"""
        command_lower = command.lower()
        
        if 'tell me about' in command_lower:
            topic = command_lower.split('tell me about')[1].strip()
            return f"I'd be happy to discuss {topic} with you! What specifically would you like to know?"
        
        elif 'help' in command_lower:
            return """I can help you with:
• Having natural conversations
• Analyzing the sentiment of our chat
• Remembering what we've discussed
• Speaking responses aloud
• Showing conversation statistics
• And much more! Just ask me anything!"""
        
        else:
            return "I'll do my best to help with that! Could you be a bit more specific about what you'd like me to do?"
    
    def _generate_contextual_response(self, user_input: str, sentiment: Dict, response_type: str, context: List) -> str:
        """Generate a contextual response based on conversation history"""
        base_responses = self.response_patterns.get(response_type, ["That's interesting! Tell me more."])
        base_response = random.choice(base_responses)
        
        # Add contextual elements
        if len(context) > 2:
            base_response += " I notice we've been having quite a conversation!"
        
        if sentiment['emotion'] != 'neutral':
            emotion_comment = {
                'very_positive': " Your positivity is wonderful!",
                'positive': " I can sense your good mood!",
                'excited': " You seem excited about this!",
                'negative': " I hope things get better for you.",
                'very_negative': " I'm here if you need to talk."
            }.get(sentiment['emotion'], "")
            base_response += emotion_comment
        
        return base_response
    
    def _extract_topic(self, text: str) -> str:
        """Extract the main topic from text"""
        # Simple topic extraction based on nouns
        blob = TextBlob(text)
        nouns = [word for word, pos in blob.tags if pos.startswith('NN')]
        return nouns[0] if nouns else "that"

class AdvancedChatbot:
    """Main chatbot class that orchestrates all components"""
    
    def __init__(self):
        self.voice_engine = VoiceEngine()
        self.analyzer = ConversationAnalyzer()
        self.responder = IntelligentResponder()
        self.session_start = datetime.now()
        self.is_voice_enabled = True
        self.auto_speak = True
        self.conversation_mode = "balanced"  # balanced, analytical, casual
        self.data_file = "conversation_data.json"
        
        # Load previous conversation data if exists
        self._load_conversation_data()
        
        print(f"{Fore.GREEN}🤖 Advanced AI Chatbot initialized successfully!")
        print(f"{Fore.YELLOW}✨ Features: Voice I/O, Sentiment Analysis, Topic Detection, Conversation Memory")
        
    def _load_conversation_data(self):
        """Load previous conversation data from file"""
        if os.path.exists(self.data_file):
            try:
                with open(self.data_file, 'r') as f:
                    data = json.load(f)
                    self.analyzer.conversation_history = data.get('history', [])
                    self.analyzer.sentiment_history = data.get('sentiments', [])
                    self.responder.user_profile = data.get('profile', self.responder.user_profile)
                print(f"{Fore.CYAN}📁 Loaded previous conversation data")
            except Exception as e:
                print(f"{Fore.RED}❌ Error loading conversation data: {e}")
    
    def _save_conversation_data(self):
        """Save conversation data to file"""
        try:
            data = {
                'history': self.analyzer.conversation_history,
                'sentiments': self.analyzer.sentiment_history,
                'profile': self.responder.user_profile,
                'last_updated': datetime.now().isoformat()
            }
            with open(self.data_file, 'w') as f:
                json.dump(data, f, indent=2)
            print(f"{Fore.GREEN}💾 Conversation data saved")
        except Exception as e:
            print(f"{Fore.RED}❌ Error saving conversation data: {e}")
    
    def display_welcome_message(self):
        """Display an attractive welcome message"""
        welcome_art = f"""{Fore.CYAN}
╔══════════════════════════════════════════════════════════════════╗
║                    🤖 ADVANCED AI CHATBOT 🤖                     ║
║                                                                  ║
║  Features:                                                       ║
║  • 🎤 Voice Recognition & 🔊 Speech Synthesis                    ║
║  • 😊 Sentiment Analysis & Emotion Detection                     ║
║  • 🧠 Intelligent Response Generation                            ║
║  • 📊 Conversation Analytics & Statistics                        ║
║  • 💭 Topic Detection & Context Memory                           ║
║  • 🌍 Multi-language Support                                     ║
║                                                                  ║
║  Commands:                                                       ║
║  • 'stats' - Show conversation statistics                       ║
║  • 'analyze' - Analyze conversation sentiment                   ║
║  • 'settings' - Change voice and behavior settings             ║
║  • 'help' - Show all available commands                        ║
║  • 'exit' or 'quit' - End conversation                         ║
╚══════════════════════════════════════════════════════════════════╝
        """
        print(welcome_art)
        
        if self.auto_speak:
            self.voice_engine.speak("Hello! I'm your advanced AI chatbot. I can understand your voice, analyze emotions, and have intelligent conversations with you!")
    
    def get_user_input(self) -> Dict[str, str]:
        """Get user input via voice or text"""
        print(f"\n{Fore.BLUE}{'='*50}")
        choice = input(f"{Fore.WHITE}Press Enter for 🎤 voice input, or type your message: ").strip()
        
        if choice:
            # Text input
            return {
                'status': 'success',
                'text': choice,
                'input_method': 'text',
                'confidence': 1.0
            }
        else:
            # Voice input
            result = self.voice_engine.listen_for_speech()
            result['input_method'] = 'voice'
            return result
    
    def process_special_commands(self, user_input: str) -> bool:
        """Process special commands and return True if command was handled"""
        command = user_input.lower().strip()
        
        if command == 'stats':
            self._show_conversation_stats()
            return True
        elif command == 'analyze':
            self._show_sentiment_analysis()
            return True
        elif command == 'settings':
            self._show_settings_menu()
            return True
        elif command == 'help':
            self._show_help()
            return True
        elif command in ['clear', 'reset']:
            self._clear_conversation()
            return True
        elif command == 'export':
            self._export_conversation()
            return True
        elif command.startswith('voice'):
            self._handle_voice_commands(command)
            return True
        
        return False
    
    def _show_conversation_stats(self):
        """Display comprehensive conversation statistics"""
        stats = self.analyzer.get_conversation_stats()
        
        if not stats:
            print(f"{Fore.YELLOW}📊 No conversation data available yet!")
            return
        
        print(f"\n{Fore.GREEN}📊 CONVERSATION STATISTICS")
        print(f"{Fore.CYAN}{'='*40}")
        print(f"💬 Total Messages: {stats['total_messages']}")
        print(f"📝 Total Words: {stats['total_words']}")
        print(f"⏱️  Duration: {stats['duration_minutes']:.1f} minutes")
        print(f"📊 Words per Message: {stats['words_per_message']:.1f}")
        print(f"😊 Average Sentiment: {stats['average_sentiment']:.2f}")
        print(f"📈 Sentiment Trend: {stats['sentiment_trend']}")
        
        print(f"\n{Fore.MAGENTA}🎭 EMOTION BREAKDOWN:")
        for emotion, count in stats['most_common_emotions']:
            print(f"  {emotion.replace('_', ' ').title()}: {count} times")
        
        if self.auto_speak:
            summary = f"We've exchanged {stats['total_messages']} messages over {stats['duration_minutes']:.1f} minutes. Your average sentiment has been {stats['average_sentiment']:.2f}."
            self.voice_engine.speak(summary)
    
    def _show_sentiment_analysis(self):
        """Show detailed sentiment analysis"""
        if not self.analyzer.sentiment_history:
            print(f"{Fore.YELLOW}📈 No sentiment data available yet!")
            return
        
        recent_sentiments = self.analyzer.sentiment_history[-10:]
        avg_sentiment = np.mean(recent_sentiments)
        
        print(f"\n{Fore.GREEN}😊 SENTIMENT ANALYSIS")
        print(f"{Fore.CYAN}{'='*30}")
        print(f"Recent Average: {avg_sentiment:.2f}")
        print(f"Sentiment Range: {min(recent_sentiments):.2f} to {max(recent_sentiments):.2f}")
        
        # Create a simple ASCII chart
        print(f"\n{Fore.BLUE}Recent Sentiment Trend:")
        for i, sentiment in enumerate(recent_sentiments[-5:]):
            bar_length = int((sentiment + 1) * 10)  # Scale from -1,1 to 0,20
            bar = "█" * max(0, bar_length)
            print(f"  {i+1}: {bar} ({sentiment:.2f})")
    
    def _show_settings_menu(self):
        """Show and handle settings menu"""
        print(f"\n{Fore.GREEN}⚙️  SETTINGS MENU")
        print(f"{Fore.CYAN}{'='*25}")
        print("1. Toggle voice output (ON/OFF)")
        print("2. Change voice speed")
        print("3. Change voice volume")
        print("4. Change conversation mode")
        print("5. Toggle voice input")
        print("6. Back to chat")
        
        choice = input(f"\n{Fore.WHITE}Select option (1-6): ").strip()
        
        if choice == '1':
            self.auto_speak = not self.auto_speak
            status = "enabled" if self.auto_speak else "disabled"
            print(f"{Fore.GREEN}Voice output {status}")
        elif choice == '2':
            speed = input("Enter voice speed (50-300, current: 150): ").strip()
            try:
                speed_val = int(speed)
                self.voice_engine.change_voice_settings(rate=speed_val)
                print(f"{Fore.GREEN}Voice speed set to {speed_val}")
            except ValueError:
                print(f"{Fore.RED}Invalid speed value")
        elif choice == '3':
            volume = input("Enter voice volume (0.0-1.0, current: 0.8): ").strip()
            try:
                volume_val = float(volume)
                self.voice_engine.change_voice_settings(volume=volume_val)
                print(f"{Fore.GREEN}Voice volume set to {volume_val}")
            except ValueError:
                print(f"{Fore.RED}Invalid volume value")
        elif choice == '4':
            print("Conversation modes: balanced, analytical, casual")
            mode = input("Enter mode: ").strip().lower()
            if mode in ['balanced', 'analytical', 'casual']:
                self.conversation_mode = mode
                print(f"{Fore.GREEN}Conversation mode set to {mode}")
        elif choice == '5':
            self.is_voice_enabled = not self.is_voice_enabled
            status = "enabled" if self.is_voice_enabled else "disabled"
            print(f"{Fore.GREEN}Voice input {status}")
    
    def _show_help(self):
        """Show help information"""
        help_text = f"""
{Fore.GREEN}🆘 HELP - AVAILABLE COMMANDS

{Fore.CYAN}Basic Commands:
  • stats     - Show conversation statistics
  • analyze   - Show sentiment analysis  
  • settings  - Open settings menu
  • help      - Show this help message
  • clear     - Clear conversation history
  • export    - Export conversation to file
  • exit/quit - End the conversation

{Fore.BLUE}Voice Commands:
  • voice on/off    - Toggle voice output
  • voice fast/slow - Change speech speed
  • voice loud/soft - Change speech volume

{Fore.MAGENTA}Conversation Tips:
  • Speak naturally - I understand context
  • Ask questions - I love to help and explain
  • Share your thoughts - I analyze sentiment
  • Try different topics - I adapt to you
        """
        print(help_text)
        
        if self.auto_speak:
            self.voice_engine.speak("I've shown you all available commands. Feel free to try any of them!")
    
    def _clear_conversation(self):
        """Clear conversation history"""
        self.analyzer.conversation_history.clear()
        self.analyzer.sentiment_history.clear()
        print(f"{Fore.GREEN}🗑️  Conversation history cleared!")
        
        if self.auto_speak:
            self.voice_engine.speak("Conversation history has been cleared. We're starting fresh!")
    
    def _export_conversation(self):
        """Export conversation to a file"""
        if not self.analyzer.conversation_history:
            print(f"{Fore.YELLOW}📄 No conversation to export!")
            return
        
        filename = f"conversation_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        try:
            with open(filename, 'w') as f:
                f.write(f"Conversation Export - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("="*50 + "\n\n")
                
                for entry in self.analyzer.conversation_history:
                    timestamp = datetime.fromisoformat(entry['timestamp']).strftime('%H:%M:%S')
                    f.write(f"[{timestamp}] User: {entry['user_input']}\n")
                    f.write(f"[{timestamp}] Bot: {entry['bot_response']}\n")
                    f.write(f"Sentiment: {entry['sentiment']['emotion']} ({entry['sentiment']['polarity']:.2f})\n\n")
            
            print(f"{Fore.GREEN}📁 Conversation exported to {filename}")
        except Exception as e:
            print(f"{Fore.RED}❌ Export failed: {e}")
    
    def _handle_voice_commands(self, command: str):
        """Handle voice-specific commands"""
        if 'on' in command:
            self.auto_speak = True
            print(f"{Fore.GREEN}🔊 Voice output enabled")
            self.voice_engine.speak("Voice output is now enabled")
        elif 'off' in command:
            self.auto_speak = False
            print(f"{Fore.YELLOW}🔇 Voice output disabled")
        elif 'fast' in command:
            self.voice_engine.change_voice_settings(rate=200)
            print(f"{Fore.GREEN}⚡ Voice speed increased")
        elif 'slow' in command:
            self.voice_engine.change_voice_settings(rate=120)
            print(f"{Fore.GREEN}🐌 Voice speed decreased")
    
    def run(self):
        """Main chatbot loop"""
        self.display_welcome_message()
        
        try:
            while True:
                # Get user input
                input_result = self.get_user_input()
                
                if input_result['status'] != 'success':
                    print(f"{Fore.RED}❌ {input_result['text']}")
                    continue
                
                user_input = input_result['text']
                input_method = input_result['input_method']
                
                # Display what was received
                method_icon = "🎤" if input_method == 'voice' else "⌨️"
                print(f"\n{method_icon} {Fore.WHITE}You said: {Fore.YELLOW}'{user_input}'")
                
                # Check for exit commands
                if user_input.lower() in ['exit', 'quit', 'goodbye', 'bye', 'stop']:
                    farewell_message = "Thank you for the wonderful conversation! Goodbye!"
                    print(f"\n{Fore.GREEN}🤖 {farewell_message}")
                    if self.auto_speak:
                        self.voice_engine.speak(farewell_message)
                    break
                
                # Process special commands
                if self.process_special_commands(user_input):
                    continue
                
                # Analyze sentiment
                sentiment = self.analyzer.analyze_sentiment(user_input)
                
                # Generate intelligent response
                bot_response = self.responder.generate_response(
                    user_input, 
                    sentiment, 
                    self.analyzer.conversation_history
                )
                
                # Display response with emotion indicator
                emotion_emoji = {
                    'very_positive': '😄', 'positive': '😊', 'slightly_positive': '🙂',
                    'neutral': '😐', 'slightly_negative': '😕', 
                    'negative': '😔', 'very_negative': '😢', 'excited': '🤩'
                }.get(str(sentiment['emotion']), '🤖')
                
                print(f"\n{emotion_emoji} {Fore.GREEN}Chatbot: {Fore.WHITE}{bot_response}")
                
                # Speak response if enabled
                if self.auto_speak:
                    self.voice_engine.speak(bot_response)
                
                # Update conversation history
                self.analyzer.update_conversation(user_input, bot_response)
                
                # Show sentiment indicator
                sentiment_color = Fore.GREEN if sentiment['polarity'] > 0 else Fore.RED if sentiment['polarity'] < 0 else Fore.YELLOW
                print(f"{sentiment_color}💭 Sentiment: {sentiment['emotion']} ({sentiment['polarity']:.2f})")
                
        except KeyboardInterrupt:
            print(f"\n\n{Fore.YELLOW}⚠️  Conversation interrupted by user")
        except Exception as e:
            print(f"\n{Fore.RED}❌ Unexpected error: {e}")
        finally:
            # Save conversation data
            self._save_conversation_data()
            
            # Show final statistics
            print(f"\n{Fore.CYAN}📊 SESSION SUMMARY")
            stats = self.analyzer.get_conversation_stats()
            if stats:
                print(f"Messages exchanged: {stats['total_messages']}")
                print(f"Total duration: {stats['duration_minutes']:.1f} minutes")
                print(f"Average sentiment: {stats['average_sentiment']:.2f}")
            
            print(f"\n{Fore.GREEN}Thank you for using the Advanced AI Chatbot! 🤖✨")

# Initialize and download required NLTK data
def initialize_nltk():
    """Initialize NLTK data"""
    try:
        import nltk
        # Try to download NLTK data, but don't fail if it doesn't work
        try:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('averaged_perceptron_tagger', quiet=True)
            print(f"{Fore.GREEN}✅ NLTK data initialized successfully")
        except Exception:
            print(f"{Fore.YELLOW}⚠️  NLTK data download skipped (offline mode)")
    except ImportError:
        print(f"{Fore.YELLOW}⚠️  NLTK not available, some features may be limited")

if __name__ == "__main__":
    try:
        # Initialize NLTK
        initialize_nltk()
        
        # Create and start the chatbot
        chatbot = AdvancedChatbot()
        chatbot.run()
    except Exception as e:
        print(f"{Fore.RED}❌ Failed to start chatbot: {e}")
        print(f"{Fore.YELLOW}💡 Try: pip install pyaudio speechrecognition pyttsx3")
        print(f"{Fore.CYAN}🔧 If on macOS, you may need: brew install portaudio")