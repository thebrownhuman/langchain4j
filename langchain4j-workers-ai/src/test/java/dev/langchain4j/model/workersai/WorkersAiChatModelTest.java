package dev.langchain4j.model.workersai;

import static org.assertj.core.api.Assertions.assertThat;

import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.http.client.MockHttpClient;
import dev.langchain4j.http.client.MockHttpClientBuilder;
import dev.langchain4j.http.client.SuccessfulHttpResponse;
import dev.langchain4j.model.chat.response.ChatResponse;
import org.junit.jupiter.api.Test;

class WorkersAiChatModelTest {

    @Test
    void should_send_previous_answers_with_role_assistant() {
        // given
        MockHttpClient httpClient = MockHttpClient.thatAlwaysResponds(SuccessfulHttpResponse.builder()
                .statusCode(200)
                .body(
                        "{\"result\":{\"response\":\"Your name is Klaus.\"},\"success\":true,\"errors\":[],\"messages\":[]}")
                .build());
        WorkersAiChatModel model = WorkersAiChatModel.builder()
                .httpClientBuilder(new MockHttpClientBuilder(httpClient))
                .accountId("account")
                .apiToken("token")
                .modelName("@cf/meta/llama-3-8b-instruct")
                .build();

        // when
        ChatResponse response = model.chat(
                SystemMessage.from("Be polite."),
                UserMessage.from("My name is Klaus."),
                AiMessage.from("Hi Klaus!"),
                UserMessage.from("What is my name?"));

        // then
        assertThat(response.aiMessage().text()).isEqualTo("Your name is Klaus.");
        assertThat(httpClient.request().body()).isEqualToIgnoringWhitespace("""
                {
                  "messages": [
                    {"role": "system", "content": "Be polite."},
                    {"role": "user", "content": "My name is Klaus."},
                    {"role": "assistant", "content": "Hi Klaus!"},
                    {"role": "user", "content": "What is my name?"}
                  ]
                }
                """);
    }
}
