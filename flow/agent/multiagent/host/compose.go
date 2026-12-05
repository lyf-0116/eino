/*
 * Copyright 2024 CloudWeGo Authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package host

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"strconv"
	"strings"

	"github.com/cloudwego/eino/components/model"
	"github.com/cloudwego/eino/compose"
	"github.com/cloudwego/eino/flow/agent"
	"github.com/cloudwego/eino/schema"
)

const (
	defaultHostNodeKey                 = "host" // the key of the host node in the graph
	defaultHostPrompt                  = "decide which tool is best for the task and call only the best tool."
	specialistsAnswersCollectorNodeKey = "specialist_answers_collect"
	singleIntentAnswerNodeKey          = "single_intent_answer"
	multiIntentSummarizeNodeKey        = "multi_intents_summarize"
	defaultSummarizerPrompt            = "summarize the answers from the specialists into a single answer."
	map2ListConverterNodeKey           = "map_to_list"

	specialistOutputKeySeparator = "#"
)

type state struct {
	msgs              []*schema.Message
	isMultipleIntents bool
	// specialistTasks keeps every tool call issued by the host, in the host output order.
	// The key is the specialist node key, so a specialist selected more than once runs once per call.
	specialistTasks map[string][]*specialistTask
	// toolCallOrder keeps the output keys (specialist name + call index) in host tool call order,
	// so multi-intent answers can be realigned with their sub-questions when summarizing.
	toolCallOrder []string
}

// specialistTask is a single hand-off from the host to a specialist.
type specialistTask struct {
	index  int
	reason string
}

// specialistArguments is the JSON arguments of a host tool call.
type specialistArguments struct {
	Reason string `json:"reason"`
}

// specialistOutputKey builds a unique output key for a single tool call,
// so repeated calls to the same specialist do not overwrite each other.
func specialistOutputKey(specialistName string, index int) string {
	return specialistName + specialistOutputKeySeparator + strconv.Itoa(index)
}

// parseSpecialistReason extracts the "reason" argument from a host tool call.
// A missing or malformed reason is not fatal: the specialist simply gets an empty reason.
func parseSpecialistReason(arguments string) string {
	trimmed := strings.TrimSpace(arguments)
	if trimmed == "" {
		return ""
	}

	var args specialistArguments
	if err := json.Unmarshal([]byte(trimmed), &args); err != nil {
		return ""
	}

	return args.Reason
}

// NewMultiAgent creates a new host multi-agent system.
//
// IMPORTANT!! For models that don't output tool calls in the first streaming chunk (e.g. Claude)
// the default StreamToolCallChecker may not work properly since it only checks the first chunk for tool calls.
// In such cases, you need to implement a custom StreamToolCallChecker that can properly detect tool calls.
func NewMultiAgent(ctx context.Context, config *MultiAgentConfig) (*MultiAgent, error) {
	if err := config.validate(); err != nil {
		return nil, err
	}

	hostKeyName := defaultHostNodeKey
	if config.HostNodeName != "" {
		hostKeyName = config.HostNodeName
	}

	var (
		hostPrompt      = config.Host.SystemPrompt
		name            = config.Name
		toolCallChecker = config.StreamToolCallChecker
	)

	if len(hostPrompt) == 0 {
		hostPrompt = defaultHostPrompt
	}

	if len(name) == 0 {
		name = "host multi agent"
	}

	if toolCallChecker == nil {
		toolCallChecker = firstChunkStreamToolCallChecker
	}

	g := compose.NewGraph[[]*schema.Message, *schema.Message](
		compose.WithGenLocalState(func(context.Context) *state { return &state{} }))

	if err := g.AddPassthroughNode(specialistsAnswersCollectorNodeKey); err != nil {
		return nil, err
	}

	agentTools := make([]*schema.ToolInfo, 0, len(config.Specialists))
	agentMap := make(map[string]bool, len(config.Specialists)+1)
	for i := range config.Specialists {
		specialist := config.Specialists[i]

		agentTools = append(agentTools, &schema.ToolInfo{
			Name: specialist.Name,
			Desc: specialist.IntendedUse,
			ParamsOneOf: schema.NewParamsOneOfByParams(map[string]*schema.ParameterInfo{
				"reason": {
					Type: schema.String,
					Desc: "the reason to call this tool",
				},
			}),
		})

		if err := addSpecialistAgent(specialist, g); err != nil {
			return nil, err
		}

		agentMap[specialist.Name] = true
	}

	chatModel, err := agent.ChatModelWithTools(config.Host.ChatModel, config.Host.ToolCallingModel, agentTools)
	if err != nil {
		return nil, err
	}

	if err = addHostAgent(chatModel, hostPrompt, g, hostKeyName); err != nil {
		return nil, err
	}

	const convertorName = "msg2MsgList"
	if err = g.AddLambdaNode(convertorName, compose.ToList[*schema.Message](), compose.WithNodeName("converter")); err != nil {
		return nil, err
	}

	if err = addDirectAnswerBranch(convertorName, g, toolCallChecker); err != nil {
		return nil, err
	}

	if err = addMultiSpecialistsBranch(convertorName, agentMap, g); err != nil {
		return nil, err
	}

	if err = addSingleIntentAnswerNode(g); err != nil {
		return nil, err
	}

	if err = addMultiIntentsSummarizeNode(config.Summarizer, g); err != nil {
		return nil, err
	}

	if err = addAfterSpecialistsBranch(g); err != nil {
		return nil, err
	}

	compileOpts := []compose.GraphCompileOption{compose.WithNodeTriggerMode(compose.AnyPredecessor), compose.WithGraphName(name)}
	r, err := g.Compile(ctx, compileOpts...)
	if err != nil {
		return nil, err
	}

	return &MultiAgent{
		runnable:         r,
		graph:            g,
		graphAddNodeOpts: []compose.GraphAddNodeOpt{compose.WithGraphCompileOptions(compileOpts...)},
	}, nil
}

func addSpecialistAgent(specialist *Specialist, g *compose.Graph[[]*schema.Message, *schema.Message]) error {
	buildSpecialistInput := func(st *state, task *specialistTask) []*schema.Message {
		reason := task.reason
		if reason == "" {
			return st.msgs
		}

		return append([]*schema.Message{{
			Role:    schema.User,
			Content: reason,
		}}, st.msgs...)
	}

	if specialist.Invokable != nil || specialist.Streamable != nil {
		invokable := func(ctx context.Context, _ []*schema.Message, opts ...agent.AgentOption) (map[string]any, error) {
			output := map[string]any{}

			err := compose.ProcessState(ctx, func(_ context.Context, st *state) error {
				for _, task := range st.specialistTasks[specialist.Name] {
					msg, err := specialist.Invokable(ctx, buildSpecialistInput(st, task), opts...)
					if err != nil {
						return err
					}
					output[specialistOutputKey(specialist.Name, task.index)] = msg
				}
				return nil
			})
			if err != nil {
				return nil, err
			}

			return output, nil
		}

		streamable := func(ctx context.Context, _ []*schema.Message, opts ...agent.AgentOption) (*schema.StreamReader[map[string]any], error) {
			return streamIndexedSpecialistResults(ctx, specialist.Name,
				buildSpecialistInput,
				func(ctx context.Context, input []*schema.Message) (*schema.StreamReader[*schema.Message], error) {
					return specialist.Streamable(ctx, input, opts...)
				}), nil
		}

		lambda, err := compose.AnyLambda(invokable, streamable, nil, nil, compose.WithLambdaType("Specialist"))
		if err != nil {
			return err
		}

		if err := g.AddLambdaNode(specialist.Name, lambda,
			compose.WithNodeName(specialist.Name)); err != nil {
			return err
		}
	} else if specialist.ChatModel != nil {
		lambda, err := compose.AnyLambda(
			func(ctx context.Context, _ []*schema.Message, _ ...agent.AgentOption) (map[string]any, error) {
				output := map[string]any{}

				err := compose.ProcessState(ctx, func(_ context.Context, st *state) error {
					for _, task := range st.specialistTasks[specialist.Name] {
						msg, err := specialist.ChatModel.Generate(ctx, withSystemPrompt(specialist.SystemPrompt, buildSpecialistInput(st, task)))
						if err != nil {
							return err
						}
						output[specialistOutputKey(specialist.Name, task.index)] = msg
					}
					return nil
				})
				if err != nil {
					return nil, err
				}

				return output, nil
			},
			func(ctx context.Context, _ []*schema.Message, _ ...agent.AgentOption) (*schema.StreamReader[map[string]any], error) {
				return streamIndexedSpecialistResults(ctx, specialist.Name,
					func(st *state, task *specialistTask) []*schema.Message {
						return withSystemPrompt(specialist.SystemPrompt, buildSpecialistInput(st, task))
					},
					func(ctx context.Context, input []*schema.Message) (*schema.StreamReader[*schema.Message], error) {
						return specialist.ChatModel.Stream(ctx, input)
					}), nil
			},
			nil, nil, compose.WithLambdaType("Specialist"))
		if err != nil {
			return err
		}

		if err := g.AddLambdaNode(specialist.Name, lambda, compose.WithNodeName(specialist.Name)); err != nil {
			return err
		}
	}

	return g.AddEdge(specialist.Name, specialistsAnswersCollectorNodeKey)
}

func withSystemPrompt(systemPrompt string, msgs []*schema.Message) []*schema.Message {
	if len(systemPrompt) == 0 {
		return msgs
	}

	return append([]*schema.Message{{
		Role:    schema.System,
		Content: systemPrompt,
	}}, msgs...)
}

// indexedStream is the stream produced by one specialist for one tool call.
type indexedStream struct {
	key string
	sr  *schema.StreamReader[*schema.Message]
	err error
}

// indexedStreamCall is a resolved specialist invocation: the input messages are
// already built so the actual call never needs to touch the graph state.
type indexedStreamCall struct {
	key   string
	input []*schema.Message
}

// streamIndexedSpecialistResults runs streamCall once per tool call assigned to the specialist
// and merges the outputs into a single stream of keyed map chunks.
// Each chunk keeps its tool call index in the map key so answers never overwrite each other.
func streamIndexedSpecialistResults(
	ctx context.Context,
	specialistName string,
	buildInput func(st *state, task *specialistTask) []*schema.Message,
	streamCall func(ctx context.Context, input []*schema.Message) (*schema.StreamReader[*schema.Message], error),
) *schema.StreamReader[map[string]any] {
	var calls []indexedStreamCall
	_ = compose.ProcessState(ctx, func(_ context.Context, st *state) error {
		calls = make([]indexedStreamCall, 0, len(st.specialistTasks[specialistName]))
		for _, task := range st.specialistTasks[specialistName] {
			calls = append(calls, indexedStreamCall{
				key:   specialistOutputKey(specialistName, task.index),
				input: buildInput(st, task),
			})
		}
		return nil
	})

	resultCh := make(chan indexedStream, 1)

	go func() {
		defer close(resultCh)

		for _, call := range calls {
			sr, err := streamCall(ctx, call.input)
			select {
			case resultCh <- indexedStream{
				key: call.key,
				sr:  sr,
				err: err,
			}:
			case <-ctx.Done():
				if sr != nil {
					sr.Close()
				}
				return
			}
			if err != nil {
				return
			}
		}
	}()

	sr, sw := schema.Pipe[map[string]any](0)
	go func() {
		defer sw.Close()

		for {
			select {
			case <-ctx.Done():
				return
			case result, ok := <-resultCh:
				if !ok {
					return
				}

				if result.err != nil {
					sw.Send(nil, result.err)
					return
				}

				for {
					chunk, err := result.sr.Recv()
					if err == io.EOF {
						break
					}
					if err != nil {
						sw.Send(nil, err)
						return
					}
					if sw.Send(map[string]any{result.key: chunk}, nil) {
						result.sr.Close()
						return
					}
				}
				result.sr.Close()
			}
		}
	}()

	return sr
}

func addHostAgent(model model.BaseChatModel, prompt string, g *compose.Graph[[]*schema.Message, *schema.Message], hostNodeName string) error {
	preHandler := func(_ context.Context, input []*schema.Message, state *state) ([]*schema.Message, error) {
		state.msgs = input
		if len(prompt) == 0 {
			return input, nil
		}
		return append([]*schema.Message{{
			Role:    schema.System,
			Content: prompt,
		}}, input...), nil
	}
	if err := g.AddChatModelNode(defaultHostNodeKey, model, compose.WithStatePreHandler(preHandler), compose.WithNodeName(hostNodeName)); err != nil {
		return err
	}

	return g.AddEdge(compose.START, defaultHostNodeKey)
}

func addDirectAnswerBranch(convertorName string, g *compose.Graph[[]*schema.Message, *schema.Message],
	toolCallChecker func(ctx context.Context, modelOutput *schema.StreamReader[*schema.Message]) (bool, error)) error {
	// handles the case where the host agent returns a direct answer, instead of handling off to any specialist
	branch := compose.NewStreamGraphBranch(func(ctx context.Context, sr *schema.StreamReader[*schema.Message]) (endNode string, err error) {
		isToolCall, err := toolCallChecker(ctx, sr)
		if err != nil {
			return "", err
		}
		if isToolCall {
			return convertorName, nil
		}
		return compose.END, nil
	}, map[string]bool{convertorName: true, compose.END: true})

	return g.AddBranch(defaultHostNodeKey, branch)
}

func addMultiSpecialistsBranch(convertorName string, agentMap map[string]bool, g *compose.Graph[[]*schema.Message, *schema.Message]) error {
	branch := compose.NewGraphMultiBranch(func(ctx context.Context, input []*schema.Message) (map[string]bool, error) {
		if len(input) != 1 {
			return nil, fmt.Errorf("host agent output %d messages, but expected 1", len(input))
		}

		toolCalls := input[0].ToolCalls
		if len(toolCalls) == 0 {
			return nil, fmt.Errorf("host agent output no tool calls, but expected at least one")
		}

		results := make(map[string]bool, len(toolCalls))

		err := compose.ProcessState(ctx, func(_ context.Context, st *state) error {
			st.specialistTasks = make(map[string][]*specialistTask, len(toolCalls))
			st.toolCallOrder = make([]string, 0, len(toolCalls))
			st.isMultipleIntents = len(toolCalls) > 1

			for index, toolCall := range toolCalls {
				name := toolCall.Function.Name
				if !agentMap[name] {
					return fmt.Errorf("host agent returned unknown specialist: %s", name)
				}

				results[name] = true
				st.specialistTasks[name] = append(st.specialistTasks[name], &specialistTask{
					index:  index,
					reason: parseSpecialistReason(toolCall.Function.Arguments),
				})
				st.toolCallOrder = append(st.toolCallOrder, specialistOutputKey(name, index))
			}

			return nil
		})
		if err != nil {
			return nil, err
		}

		return results, nil
	}, agentMap)

	return g.AddBranch(convertorName, branch)
}

func addSingleIntentAnswerNode(g *compose.Graph[[]*schema.Message, *schema.Message]) error {
	rc := func(ctx context.Context, input *schema.StreamReader[map[string]any]) (*schema.StreamReader[*schema.Message], error) {
		return schema.StreamReaderWithConvert(input, func(msgs map[string]any) (*schema.Message, error) {
			if len(msgs) != 1 {
				return nil, fmt.Errorf("host agent output %d messages, but expected 1", len(msgs))
			}
			for _, msg := range msgs {
				return msg.(*schema.Message), nil
			}
			return nil, schema.ErrNoValue
		}), nil
	}

	_ = g.AddLambdaNode(singleIntentAnswerNodeKey, compose.TransformableLambda(rc))
	return g.AddEdge(singleIntentAnswerNodeKey, compose.END)
}

func addAfterSpecialistsBranch(g *compose.Graph[[]*schema.Message, *schema.Message]) error {
	ab := func(ctx context.Context, _ *schema.StreamReader[map[string]any]) (string, error) {
		var isMultipleIntents bool
		_ = compose.ProcessState(ctx, func(_ context.Context, state *state) error {
			isMultipleIntents = state.isMultipleIntents
			return nil
		})

		if !isMultipleIntents {
			return singleIntentAnswerNodeKey, nil
		}

		return map2ListConverterNodeKey, nil
	}

	b := compose.NewStreamGraphBranch(ab, map[string]bool{
		singleIntentAnswerNodeKey: true,
		map2ListConverterNodeKey:  true,
	})

	return g.AddBranch(specialistsAnswersCollectorNodeKey, b)
}

func addMultiIntentsSummarizeNode(summarizer *Summarizer, g *compose.Graph[[]*schema.Message, *schema.Message]) error {
	map2list := func(ctx context.Context, input map[string]any) ([]*schema.Message, error) {
		var (
			output  []*schema.Message
			order   []string
			missing []string
		)

		err := compose.ProcessState(ctx, func(_ context.Context, st *state) error {
			order = st.toolCallOrder
			return nil
		})
		if err != nil {
			return nil, err
		}

		for _, key := range order {
			value, ok := input[key]
			if !ok {
				missing = append(missing, key)
				continue
			}
			output = append(output, value.(*schema.Message))
		}

		if len(missing) > 0 {
			return nil, fmt.Errorf("missing specialist answers for tool calls: %s", strings.Join(missing, ", "))
		}

		if len(output) != len(input) {
			return nil, fmt.Errorf("specialist answers count %d does not match tool calls count %d", len(input), len(order))
		}

		return output, nil
	}

	_ = g.AddLambdaNode(map2ListConverterNodeKey, compose.InvokableLambda(map2list))

	if summarizer != nil {
		_ = g.AddChatModelNode(multiIntentSummarizeNodeKey, summarizer.ChatModel,
			compose.WithStatePreHandler(func(ctx context.Context, in []*schema.Message, state *state) ([]*schema.Message, error) {
				var (
					out          []*schema.Message
					systemPrompt = defaultSummarizerPrompt
				)
				if summarizer.SystemPrompt != "" {
					systemPrompt = summarizer.SystemPrompt
				}
				out = append(out, &schema.Message{
					Role:    schema.System,
					Content: systemPrompt,
				})

				out = append(out, state.msgs...)
				out = append(out, in...)
				return out, nil
			}))
		_ = g.AddEdge(map2ListConverterNodeKey, multiIntentSummarizeNodeKey)
		return g.AddEdge(multiIntentSummarizeNodeKey, compose.END)
	}

	s := func(ctx context.Context, input []*schema.Message) (*schema.Message, error) {
		output := &schema.Message{
			Role: schema.Assistant,
		}

		for _, msg := range input {
			output.Content += msg.Content + "\n"
		}

		return output, nil
	}

	_ = g.AddLambdaNode(multiIntentSummarizeNodeKey, compose.InvokableLambda(s))
	_ = g.AddEdge(map2ListConverterNodeKey, multiIntentSummarizeNodeKey)
	return g.AddEdge(multiIntentSummarizeNodeKey, compose.END)
}
