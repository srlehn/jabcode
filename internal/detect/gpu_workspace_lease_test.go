//go:build !js

package detect

import (
	"testing"
	"time"
)

const leaseTestBound = 5 * time.Second

// leasedSession takes the lease the way begin does and returns the session
// holding it. Without a workspace it exercises the lease alone, so these tests
// need no adapter.
func leasedSession(lease *gpuWorkspaceLease) *GPUDecodeSession {
	lease.acquire()
	return lease.newSession(nil)
}

// acquireWithin fails the test unless acquire returns inside the bound, and
// returns the session that then holds the lease.
func acquireWithin(t *testing.T, lease *gpuWorkspaceLease) *GPUDecodeSession {
	t.Helper()
	got := make(chan *GPUDecodeSession, 1)
	go func() { got <- leasedSession(lease) }()
	select {
	case session := <-got:
		return session
	case <-time.After(leaseTestBound):
		t.Fatal("acquiring the lease did not return")
		return nil
	}
}

func TestParkedLeaseIsEvictedBySequentialAcquire(t *testing.T) {
	var lease gpuWorkspaceLease
	stream := leasedSession(&lease)
	stream.Park()
	next := acquireWithin(t, &lease)
	if !stream.closing.Load() {
		t.Fatal("the parked session was not closed by the next acquisition")
	}
	// The evicted stream's next frame claims a closed session and gives it up.
	stream.unpark()
	if _, err := stream.enter(); err == nil {
		t.Fatal("an evicted session accepted an operation")
	}
	if err := stream.Close(); err != nil {
		t.Fatalf("close evicted session: %v", err)
	}
	if err := next.Close(); err != nil {
		t.Fatalf("close next session: %v", err)
	}
	acquireWithin(t, &lease).Close()
}

func TestClaimedLeaseIsNotEvicted(t *testing.T) {
	var lease gpuWorkspaceLease
	stream := leasedSession(&lease)
	stream.Park()
	stream.unpark()
	got := make(chan *GPUDecodeSession, 1)
	go func() { got <- leasedSession(&lease) }()
	select {
	case <-got:
		t.Fatal("a claimed session lost its lease")
	case <-time.After(50 * time.Millisecond):
	}
	if stream.closing.Load() {
		t.Fatal("a claimed session was closed")
	}
	if err := stream.Close(); err != nil {
		t.Fatalf("close claimed session: %v", err)
	}
	select {
	case next := <-got:
		next.Close()
	case <-time.After(leaseTestBound):
		t.Fatal("the waiting acquisition did not take the released lease")
	}
}

func TestParkWithAWaiterReleases(t *testing.T) {
	var lease gpuWorkspaceLease
	stream := leasedSession(&lease)
	got := make(chan *GPUDecodeSession, 1)
	go func() { got <- leasedSession(&lease) }()
	deadline := time.Now().Add(leaseTestBound)
	for {
		lease.stateMu.Lock()
		waiting := lease.waiting
		lease.stateMu.Unlock()
		if waiting > 0 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the second acquisition never started waiting")
		}
		time.Sleep(time.Millisecond)
	}
	stream.Park()
	select {
	case next := <-got:
		next.Close()
	case <-time.After(leaseTestBound):
		t.Fatal("parking with a waiter did not hand the lease over")
	}
	if !stream.closing.Load() {
		t.Fatal("the session that parked with a waiter stayed open")
	}
}

func TestClosingAParkedSessionClearsThePark(t *testing.T) {
	var lease gpuWorkspaceLease
	stream := leasedSession(&lease)
	stream.Park()
	if err := stream.Close(); err != nil {
		t.Fatalf("close parked session: %v", err)
	}
	if lease.parked != nil {
		t.Fatal("a closed session stayed parked")
	}
	acquireWithin(t, &lease).Close()
}
