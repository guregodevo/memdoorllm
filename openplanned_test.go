package llm

import (
	"errors"
	"fmt"
	"strings"
	"testing"
)

// A MODEL IS SERVED WHATEVER ITS STATISTICS SAY.
//
// A server opens a model on its statistics, analyzes it when there are
// none, and serves on the defaults when ANALYZE fails. It also does when
// ANALYZE ends well and its statistics still give no memory model: the
// server ended there, after 11 minutes of loads, for a model whose peaks
// did not grow with them.
func TestAModelWhoseStatisticsGiveNoModelIsServedOnTheDefaults(t *testing.T) {
	served := &Engine{}
	for name, c := range map[string]struct {
		fits       []bool // open(true), each time it is called: whether the statistics fit
		analyzeErr error
		wantOpens  []bool
		wantLog    string
	}{
		"statistics that fit":               {[]bool{true}, nil, []bool{true}, ""},
		"none, then ANALYZE's fit":          {[]bool{false, true}, nil, []bool{true, true}, "analyzing it before serving"},
		"none, and ANALYZE fails":           {[]bool{false}, errors.New("no room"), []bool{true, false}, "no room: serving on the defaults"},
		"none, and ANALYZE's give no model": {[]bool{false, false}, nil, []bool{true, true, false}, "analyzed, and"},
	} {
		t.Run(name, func(t *testing.T) {
			var opens []bool
			var log strings.Builder
			analyzed := 0
			e, err := openPlanned(&log,
				func(planned bool) (*Engine, error) {
					opens = append(opens, planned)
					if !planned {
						return served, nil
					}
					n := 0
					for _, p := range opens {
						if p {
							n++
						}
					}
					if c.fits[n-1] {
						return served, nil
					}
					return nil, fmt.Errorf("%w (a model: the fit has a negative part)", ErrNoPlanStats)
				},
				func() error { analyzed++; return c.analyzeErr })
			if err != nil || e != served {
				t.Fatalf("not served: %v", err)
			}
			if fmt.Sprint(opens) != fmt.Sprint(c.wantOpens) {
				t.Errorf("opened %v (true: on its statistics), want %v", opens, c.wantOpens)
			}
			if !strings.Contains(log.String(), c.wantLog) || (c.wantLog == "") != (log.Len() == 0) {
				t.Errorf("log %q, want it to say %q", log.String(), c.wantLog)
			}
			if want := len(c.wantOpens) > 1; (analyzed == 1) != want {
				t.Errorf("ANALYZE ran %d times", analyzed)
			}
		})
	}
	// Another failure of the open is the caller's: not hidden by the defaults.
	boom := errors.New("the weights are not whole")
	if _, err := openPlanned(&strings.Builder{}, func(bool) (*Engine, error) { return nil, boom }, func() error { return nil }); !errors.Is(err, boom) {
		t.Errorf("an open that fails otherwise gave %v", err)
	}
}
