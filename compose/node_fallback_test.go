/*
 * Copyright 2025 CloudWeGo Authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package compose

import (
	"context"
	"errors"
	"io"
	"reflect"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/cloudwego/eino/internal/serialization"
	"github.com/cloudwego/eino/schema"
)

var errWebSearchTimeout = errors.New("web search timeout")

// buildRecallFanInGraph builds the three-way parallel recall graph from the
// task narrative: vector / keyword / web retrieval all fan directly into END.
// Each path contributes a distinct map key so the default map fan-in merge
// combines them. The web path fails with errWebSearchTimeout and counts its
// invocations.
func buildRecallFanInGraph(t *testing.T, webFallback *NodeFallback) (*Graph[string, map[string]any], *atomic.Int32) {
	t.Helper()

	var webCalls atomic.Int32

	newGraph := NewGraph[string, map[string]any]()

	require.NoError(t, newGraph.AddLambdaNode("vector", InvokableLambda(
		func(_ context.Context, _ string) (map[string]any, error) {
			return map[string]any{"vector": []string{"vector-doc-1", "vector-doc-2"}}, nil
		})))
	require.NoError(t, newGraph.AddLambdaNode("keyword", InvokableLambda(
		func(_ context.Context, _ string) (map[string]any, error) {
			return map[string]any{"keyword": []string{"keyword-doc-1"}}, nil
		})))
	require.NoError(t, newGraph.AddLambdaNode("web", InvokableLambda(
		func(_ context.Context, _ string) (map[string]any, error) {
			webCalls.Add(1)
			return nil, errWebSearchTimeout
		}), WithNodeFallback(webFallback)))

	require.NoError(t, newGraph.AddEdge(START, "vector"))
	require.NoError(t, newGraph.AddEdge(START, "keyword"))
	require.NoError(t, newGraph.AddEdge(START, "web"))
	require.NoError(t, newGraph.AddEdge("vector", END))
	require.NoError(t, newGraph.AddEdge("keyword", END))
	require.NoError(t, newGraph.AddEdge("web", END))

	return newGraph, &webCalls
}

func timeoutMatcher(err error) bool {
	return errors.Is(err, errWebSearchTimeout)
}

// TestNodeFallbackInvokeFanIn verifies the headline behavior: the web path
// times out, its declaration matches, and the graph still succeeds with the
// type-correct empty substitute dispatched through writeTo into the three-way
// fan-in merge. The other two paths' results are preserved.
func TestNodeFallbackInvokeFanIn(t *testing.T) {
	ctx := context.Background()

	graph, webCalls := buildRecallFanInGraph(t, &NodeFallback{
		Match:  timeoutMatcher,
		Output: map[string]any{"web": []string{}},
	})

	runnable, err := graph.Compile(ctx)
	require.NoError(t, err)

	result, err := runnable.Invoke(ctx, "how to upgrade")
	require.NoError(t, err)

	assert.Equal(t, int32(1), webCalls.Load(), "the failed retrieval runs exactly once")

	// The default map fan-in merge combines the distinct per-path keys.
	require.Contains(t, result, "vector")
	require.Contains(t, result, "keyword")
	require.Contains(t, result, "web")

	assert.Equal(t, []string{"vector-doc-1", "vector-doc-2"}, result["vector"])
	assert.Equal(t, []string{"keyword-doc-1"}, result["keyword"])
	webDocs, ok := result["web"].([]string)
	require.True(t, ok, "fallback keeps the declared typed shape")
	assert.Empty(t, webDocs)
}

// TestNodeFallbackValueGenericConstructor exercises the type-safe static
// helper on a direct map fan-in (mergeValues map path).
func TestNodeFallbackValueGenericConstructor(t *testing.T) {
	ctx := context.Background()

	g := NewGraph[string, map[string]string]()
	require.NoError(t, g.AddLambdaNode("vector", InvokableLambda(func(_ context.Context, _ string) (map[string]string, error) {
		return map[string]string{"vector": "v"}, nil
	})))
	require.NoError(t, g.AddLambdaNode("keyword", InvokableLambda(func(_ context.Context, _ string) (map[string]string, error) {
		return map[string]string{"keyword": "k"}, nil
	})))
	var webCalls atomic.Int32
	require.NoError(t, g.AddLambdaNode("web", InvokableLambda(func(_ context.Context, _ string) (map[string]string, error) {
		webCalls.Add(1)
		return nil, errWebSearchTimeout
	}), WithNodeFallbackValue(map[string]string{"web": "degraded-empty"}, timeoutMatcher)))

	require.NoError(t, g.AddEdge(START, "vector"))
	require.NoError(t, g.AddEdge(START, "keyword"))
	require.NoError(t, g.AddEdge(START, "web"))
	require.NoError(t, g.AddEdge("vector", END))
	require.NoError(t, g.AddEdge("keyword", END))
	require.NoError(t, g.AddEdge("web", END))

	runnable, err := g.Compile(ctx)
	require.NoError(t, err)

	result, err := runnable.Invoke(ctx, "q")
	require.NoError(t, err)
	assert.Equal(t, map[string]string{
		"vector":  "v",
		"keyword": "k",
		"web":     "degraded-empty",
	}, result)
	assert.Equal(t, int32(1), webCalls.Load())
}

// TestNodeFallbackStreamFanIn is the mergeStream hazard from the task brief:
// in a streaming three-way fan-in every path must be a streamReader with the
// same chunk type. A plain typed fallback value is adapted into a correctly
// typed one-chunk stream instead of producing an early mergeStream type error.
func TestNodeFallbackStreamFanIn(t *testing.T) {
	ctx := context.Background()

	g := NewGraph[string, map[string]string]()
	require.NoError(t, g.AddLambdaNode("vector", InvokableLambda(func(_ context.Context, _ string) (map[string]string, error) {
		return map[string]string{"path": "vector", "doc": "v1"}, nil
	})))
	require.NoError(t, g.AddLambdaNode("keyword", InvokableLambda(func(_ context.Context, _ string) (map[string]string, error) {
		return map[string]string{"path": "keyword", "doc": "k1"}, nil
	})))
	var webCalls atomic.Int32
	require.NoError(t, g.AddLambdaNode("web", InvokableLambda(func(_ context.Context, _ string) (map[string]string, error) {
		webCalls.Add(1)
		return nil, errWebSearchTimeout
	}), WithNodeFallback(&NodeFallback{
		Match:  timeoutMatcher,
		Output: map[string]string{"path": "web", "doc": ""},
	})))

	require.NoError(t, g.AddEdge(START, "vector"))
	require.NoError(t, g.AddEdge(START, "keyword"))
	require.NoError(t, g.AddEdge(START, "web"))
	require.NoError(t, g.AddEdge("vector", END))
	require.NoError(t, g.AddEdge("keyword", END))
	require.NoError(t, g.AddEdge("web", END))

	runnable, err := g.Compile(ctx)
	require.NoError(t, err)

	stream, err := runnable.Stream(ctx, "query")
	require.NoError(t, err)
	defer stream.Close()

	var chunks []map[string]string
	for {
		chunk, recvErr := stream.Recv()
		if errors.Is(recvErr, io.EOF) {
			break
		}
		require.NoError(t, recvErr)
		chunks = append(chunks, chunk)
	}

	require.Len(t, chunks, 3, "each recall path contributes one chunk")
	byPath := make(map[string]map[string]string, len(chunks))
	for _, chunk := range chunks {
		byPath[chunk["path"]] = chunk
	}
	assert.Equal(t, map[string]string{"path": "vector", "doc": "v1"}, byPath["vector"])
	assert.Equal(t, map[string]string{"path": "keyword", "doc": "k1"}, byPath["keyword"])
	assert.Equal(t, map[string]string{"path": "web", "doc": ""}, byPath["web"],
		"fallback stream contributes its typed empty chunk")
	assert.Equal(t, int32(1), webCalls.Load())
}

// TestNodeFallbackStreamOutputKeyFanIn covers the streaming variant of the
// idiomatic output-keyed recall layout: each path's stream chunks are wrapped
// with its output key, and the fallback plain value is adapted and key-wrapped
// exactly like a real result so the three-way merge stays type-consistent.
func TestNodeFallbackStreamOutputKeyFanIn(t *testing.T) {
	ctx := context.Background()

	g := NewGraph[string, map[string]any]()
	require.NoError(t, g.AddLambdaNode("vector", InvokableLambda(func(_ context.Context, _ string) (map[string]string, error) {
		return map[string]string{"doc": "vector-doc"}, nil
	}), WithOutputKey("vector")))
	require.NoError(t, g.AddLambdaNode("keyword", InvokableLambda(func(_ context.Context, _ string) (map[string]string, error) {
		return map[string]string{"doc": "keyword-doc"}, nil
	}), WithOutputKey("keyword")))
	var webCalls atomic.Int32
	require.NoError(t, g.AddLambdaNode("web", InvokableLambda(func(_ context.Context, _ string) (map[string]string, error) {
		webCalls.Add(1)
		return nil, errWebSearchTimeout
	}), WithOutputKey("web"), WithNodeFallback(&NodeFallback{
		Match:  timeoutMatcher,
		Output: map[string]string{"doc": ""},
	})))

	require.NoError(t, g.AddEdge(START, "vector"))
	require.NoError(t, g.AddEdge(START, "keyword"))
	require.NoError(t, g.AddEdge(START, "web"))
	require.NoError(t, g.AddEdge("vector", END))
	require.NoError(t, g.AddEdge("keyword", END))
	require.NoError(t, g.AddEdge("web", END))

	runnable, err := g.Compile(ctx)
	require.NoError(t, err)

	stream, err := runnable.Stream(ctx, "query")
	require.NoError(t, err)
	defer stream.Close()

	byKey := map[string]map[string]string{}
	for {
		chunk, recvErr := stream.Recv()
		if errors.Is(recvErr, io.EOF) {
			break
		}
		require.NoError(t, recvErr)
		for key, raw := range chunk {
			nested, ok := raw.(map[string]string)
			require.True(t, ok, "output-keyed stream chunk should nest the node output, got %T", raw)
			byKey[key] = nested
		}
	}

	assert.Equal(t, map[string]string{"doc": "vector-doc"}, byKey["vector"])
	assert.Equal(t, map[string]string{"doc": "keyword-doc"}, byKey["keyword"])
	assert.Equal(t, map[string]string{"doc": ""}, byKey["web"])
	assert.Equal(t, int32(1), webCalls.Load())
}

// TestNodeFallbackNoMatchPropagates ensures a declaration whose matcher does
// not hit leaves the original whole-graph error behavior intact.
func TestNodeFallbackNoMatchPropagates(t *testing.T) {
	ctx := context.Background()

	graph, webCalls := buildRecallFanInGraph(t, &NodeFallback{
		Match: func(err error) bool {
			return errors.Is(err, context.Canceled)
		},
		Output: map[string]any{"path": "web"},
	})

	runnable, err := graph.Compile(ctx)
	require.NoError(t, err)

	result, err := runnable.Invoke(ctx, "q")
	require.Error(t, err)
	assert.Nil(t, result)
	assert.Contains(t, err.Error(), "web")
	assert.Contains(t, err.Error(), errWebSearchTimeout.Error())
	assert.Equal(t, int32(1), webCalls.Load())
}

// TestNodeFallbackNilMatcherCoversAll verifies that a declaration without a
// Match predicate degrades every ordinary node error.
func TestNodeFallbackNilMatcherCoversAll(t *testing.T) {
	ctx := context.Background()

	g := NewGraph[string, string]()
	require.NoError(t, g.AddLambdaNode("flaky", InvokableLambda(func(_ context.Context, _ string) (string, error) {
		return "", errors.New("boom")
	}), WithNodeFallbackValue("stable-fallback")))
	require.NoError(t, g.AddEdge(START, "flaky"))
	require.NoError(t, g.AddEdge("flaky", END))

	runnable, err := g.Compile(ctx)
	require.NoError(t, err)

	result, err := runnable.Invoke(ctx, "in")
	require.NoError(t, err)
	assert.Equal(t, "stable-fallback", result)
}

// TestNodeFallbackBuildFunc verifies the Build callback can produce the
// substitute from the settled error.
func TestNodeFallbackBuildFunc(t *testing.T) {
	ctx := context.Background()

	g := NewGraph[string, string]()
	require.NoError(t, g.AddLambdaNode("flaky", InvokableLambda(func(_ context.Context, _ string) (string, error) {
		return "", errWebSearchTimeout
	}), WithNodeFallbackFunc(func(_ context.Context, cause error) (string, error) {
		require.True(t, errors.Is(cause, errWebSearchTimeout))
		return "built-from-error", nil
	}, timeoutMatcher)))
	require.NoError(t, g.AddEdge(START, "flaky"))
	require.NoError(t, g.AddEdge("flaky", END))

	runnable, err := g.Compile(ctx)
	require.NoError(t, err)

	result, err := runnable.Invoke(ctx, "in")
	require.NoError(t, err)
	assert.Equal(t, "built-from-error", result)
}

// TestNodeFallbackCheckpointResume verifies the persistence and resume
// contract: the degraded web node is recorded by key in the checkpoint, the
// checkpoint survives serialization, and resuming does not invoke the web
// retrieval a second time. A downstream merge node observes the record via
// GetDegradedNodes across the resume boundary.
func TestNodeFallbackCheckpointResume(t *testing.T) {
	ctx := context.Background()
	store := newInMemoryStore()

	var webCalls atomic.Int32
	var resumedDegraded map[string]NodeDegradation

	g := NewGraph[string, map[string]any]()
	require.NoError(t, g.AddLambdaNode("vector", InvokableLambda(func(_ context.Context, _ string) ([]string, error) {
		return []string{"vector-doc-1", "vector-doc-2"}, nil
	}), WithOutputKey("vector")))
	require.NoError(t, g.AddLambdaNode("keyword", InvokableLambda(func(_ context.Context, _ string) ([]string, error) {
		return []string{"keyword-doc-1"}, nil
	}), WithOutputKey("keyword")))
	require.NoError(t, g.AddLambdaNode("web", InvokableLambda(func(_ context.Context, _ string) ([]string, error) {
		webCalls.Add(1)
		return nil, errWebSearchTimeout
	}), WithOutputKey("web"), WithNodeFallback(&NodeFallback{
		Match:  timeoutMatcher,
		Output: []string{},
	})))
	require.NoError(t, g.AddLambdaNode("merge", InvokableLambda(func(ctx context.Context, in map[string]any) (map[string]any, error) {
		resumedDegraded = GetDegradedNodes(ctx)
		if len(resumedDegraded) > 0 {
			keys := make([]string, 0, len(resumedDegraded))
			for key := range resumedDegraded {
				keys = append(keys, key)
			}
			in["_degraded_keys"] = keys
		}
		return in, nil
	})))

	require.NoError(t, g.AddEdge(START, "vector"))
	require.NoError(t, g.AddEdge(START, "keyword"))
	require.NoError(t, g.AddEdge(START, "web"))
	require.NoError(t, g.AddEdge("vector", "merge"))
	require.NoError(t, g.AddEdge("keyword", "merge"))
	require.NoError(t, g.AddEdge("web", "merge"))
	require.NoError(t, g.AddEdge("merge", END))

	runnable, err := g.Compile(ctx,
		WithCheckPointStore(store),
		WithInterruptAfterNodes([]string{"vector", "keyword", "web"}),
	)
	require.NoError(t, err)

	const checkpointID = "fallback-resume-cp"

	// First run: the web path degrades, the after-nodes interrupt and a
	// checkpoint is written with the pending merge input.
	_, err = runnable.Invoke(ctx, "query", WithCheckPointID(checkpointID))
	info, existed := ExtractInterruptInfo(err)
	require.True(t, existed, "expected an interrupt after the recall nodes, got: %v", err)
	require.NotNil(t, info)
	assert.Equal(t, int32(1), webCalls.Load())

	// The checkpoint carries the degraded node key and reason and round-trips
	// through the configured serializer.
	raw, ok := store.m[checkpointID]
	require.True(t, ok)
	persisted := &checkpoint{}
	require.NoError(t, (&serialization.InternalSerializer{}).Unmarshal(raw, persisted))
	require.Contains(t, persisted.DegradedNodes, "web")
	assert.Contains(t, persisted.DegradedNodes["web"].Reason, errWebSearchTimeout.Error())
	require.Contains(t, persisted.Inputs, "merge")

	// Resume from the checkpoint: only the pending merge node runs.
	result, err := runnable.Invoke(ctx, "", WithCheckPointID(checkpointID))
	require.NoError(t, err)

	assert.Equal(t, int32(1), webCalls.Load(), "degraded web retrieval must not run again on resume")
	require.Contains(t, result, "vector")
	require.Contains(t, result, "keyword")
	require.Contains(t, result, "web")

	assert.Equal(t, 0, sliceLength(result["web"]), "web fallback docs must remain empty after resume")

	require.NotNil(t, resumedDegraded, "merge node observes the degraded record on resume")
	require.Contains(t, resumedDegraded, "web")
	assert.Contains(t, resumedDegraded["web"].Reason, errWebSearchTimeout.Error())
	assert.Equal(t, []string{"web"}, stringSliceFromAny(result["_degraded_keys"]))
}

// TestRestoreTasksSkipsDegradedNodes is a focused white-box check that
// restoreTasks never recreates a task for a node already served by fallback,
// even if it appears in the rerun set.
func TestRestoreTasksSkipsDegradedNodes(t *testing.T) {
	runner := &runner{
		chanSubscribeTo: map[string]*chanCall{
			"merge": {action: &composableRunnable{}},
			"web":   {action: &composableRunnable{}},
		},
	}

	tasks, err := runner.restoreTasks(
		context.Background(),
		map[string]any{"merge": "pending-merge-input"},
		nil,
		[]string{"web"},
		map[string]*NodeDegradation{"web": {NodeKey: "web", Reason: "timeout"}},
		false,
		nil,
	)
	require.NoError(t, err)

	keys := make([]string, 0, len(tasks))
	for _, task := range tasks {
		keys = append(keys, task.nodeKey)
	}
	assert.Equal(t, []string{"merge"}, keys)
}

// TestFallbackRegistryAndContext verifies the per-run record plumbing and the
// context accessor used by downstream nodes.
func TestFallbackRegistryAndContext(t *testing.T) {
	ctx := context.Background()
	assert.Empty(t, GetDegradedNodes(ctx))

	registry := newFallbackRegistry()
	ctx = withFallbackRegistry(ctx, registry)

	registry.mark("web", errWebSearchTimeout)
	registry.restore(map[string]*NodeDegradation{"old": {NodeKey: "old", Reason: "old failure"}})

	got := GetDegradedNodes(ctx)
	require.Len(t, got, 2)
	assert.Contains(t, got, "web")
	assert.Contains(t, got["web"].Reason, errWebSearchTimeout.Error())
	assert.Contains(t, got, "old")

	snapshot := registry.snapshot()
	snapshot["web"].Reason = "mutated"
	assert.NotEqual(t, "mutated", GetDegradedNodes(ctx)["web"].Reason, "snapshot must be a copy")
}

// TestNodeFallbackValueAdaptation checks the mode/type adaptation helpers
// that prevent the nil/string mergeStream type mismatch.
func TestNodeFallbackValueAdaptation(t *testing.T) {
	action := &composableRunnable{genericHelper: newGenericHelper[any, []string]()}
	policy := &NodeFallback{}

	t.Run("invoke nil becomes typed zero", func(t *testing.T) {
		value := policy.adaptInvoke(nil, action, "")
		assert.Equal(t, reflect.TypeOf([]string{}), reflect.TypeOf(value))
	})

	t.Run("invoke output key wrapping", func(t *testing.T) {
		value := policy.adaptInvoke([]string{"doc"}, action, "web")
		wrapped, ok := value.(map[string]any)
		require.True(t, ok)
		assert.Equal(t, []string{"doc"}, wrapped["web"])
	})

	t.Run("invoke nil with output key stays keyed map", func(t *testing.T) {
		value := policy.adaptInvoke(nil, action, "web")
		wrapped, ok := value.(map[string]any)
		require.True(t, ok)
		assert.Contains(t, wrapped, "web")
		assert.Nil(t, wrapped["web"])
	})

	t.Run("stream plain value becomes typed stream", func(t *testing.T) {
		stream := policy.adaptStream([]string{"doc"}, action, "")
		assert.Equal(t, reflect.TypeOf([]string{}), stream.getChunkType())
		reader, ok := unpackStreamReader[[]string](stream)
		require.True(t, ok)
		chunk, err := reader.Recv()
		require.NoError(t, err)
		assert.Equal(t, []string{"doc"}, chunk)
	})

	t.Run("stream nil becomes typed empty stream", func(t *testing.T) {
		stream := policy.adaptStream(nil, action, "")
		assert.Equal(t, reflect.TypeOf([]string{}), stream.getChunkType())
	})

	t.Run("stream output key wrapping", func(t *testing.T) {
		stream := policy.adaptStream([]string{"doc"}, action, "web")
		assert.Equal(t, reflect.TypeOf(map[string]any{}), stream.getChunkType())
	})
}

// TestMergeValuesRejectsWrongFallbackShape pins the exact failure mode the
// fallback design must avoid: a non-stream substitute in a stream fan-in
// triggers the mergeStream per-path type check earlier than the original
// node error.
func TestMergeValuesRejectsWrongFallbackShape(t *testing.T) {
	values := []any{
		packStreamReader(schema.StreamReaderFromArray[map[string]string]([]map[string]string{{"vector": "v"}})),
		packStreamReader(schema.StreamReaderFromArray[map[string]string]([]map[string]string{{"keyword": "k"}})),
		"plain-string-fallback",
	}
	_, err := mergeValues(values, nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "mergeStream")
	assert.Contains(t, err.Error(), "unexpected type")
}

func sliceLength(value any) int {
	if value == nil {
		return 0
	}
	rv := reflect.ValueOf(value)
	if rv.Kind() == reflect.Slice || rv.Kind() == reflect.Array {
		return rv.Len()
	}
	return -1
}

func stringSliceFromAny(value any) []string {
	if value == nil {
		return nil
	}
	if values, ok := value.([]string); ok {
		return values
	}
	rv := reflect.ValueOf(value)
	if rv.Kind() != reflect.Slice && rv.Kind() != reflect.Array {
		return nil
	}
	result := make([]string, rv.Len())
	for i := 0; i < rv.Len(); i++ {
		result[i] = rv.Index(i).Interface().(string)
	}
	return result
}
