#include <juce_audio_utils/juce_audio_utils.h>
#include <algorithm>
#include <cmath>
#include <vector>
using Buf = juce::AudioBuffer<float>;

static const char* names[12] = {"Eco","Reversa","Stutter","Cinta","Demonio","Angel",
                                "Doble","Telefono","Subida","Cortes","Congelar","Deformar"};
static const juce::uint32 colours[12] = {0xff3b82f6,0xff8b5cf6,0xffec4899,0xfff59e0b,0xffef4444,0xfffde68a,
                                         0xff10b981,0xff84cc16,0xfff97316,0xff06b6d4,0xffa5f3fc,0xffd946ef};
struct Stroke { int a, b, fx; };

static float at (const float* d, int n, double p)
{
    if (p < 0 || p >= n - 1) return 0.0f;
    int i = (int) p; float f = (float) (p - i);
    return d[i] + f * (d[i + 1] - d[i]);
}

// Cambio de tono granular que conserva la duracion
static float shifted (const float* d, int n, int i, double ratio, int grain)
{
    float sum = 0;
    for (int k = 0; k < 2; ++k)
    {
        double ph = std::fmod (i + k * grain * 0.5, (double) grain);
        float w = 0.5f - 0.5f * (float) std::cos (juce::MathConstants<double>::twoPi * ph / grain);
        sum += w * at (d, n, i - ph + ph * ratio);
    }
    return sum;
}

static void apply (Buf& out, Stroke s, double sr, double bpm)
{
    const int total = out.getNumSamples(), len = s.b - s.a;
    const int beat = (int) (sr * 60.0 / bpm), fade = (int) (sr * 0.005);
    if (len < fade * 2) return;

    for (int c = 0; c < out.getNumChannels(); ++c)
    {
        float* o = out.getWritePointer (c);
        std::vector<float> in (o + s.a, o + s.b), w (in);
        const float* d = in.data();
        float lp = 0, hp = 0;

        for (int i = 0; i < len; ++i)
        {
            const float x = d[i], t = (float) i / len;
            switch (s.fx)
            {
                case 2: w[i] = d[i % juce::jmax (1, beat / 4)]; break;
                case 3: w[i] = at (d, len, i - 0.5 * i * t); break;
                case 4: w[i] = std::tanh (2.5f * shifted (d, len, i, 0.65, (int) (sr * 0.05))); break;
                case 5: w[i] = 0.6f * x + 0.6f * shifted (d, len, i, 2.0, (int) (sr * 0.03)); break;
                case 6: w[i] = 0.7f * x + 0.6f * shifted (d, len, i, c == 0 ? 1.008 : 0.992, (int) (sr * 0.06)); break;
                case 7: lp += 0.35f * (x - lp); hp += 0.04f * (lp - hp); w[i] = std::tanh (3.0f * (lp - hp)); break;
                case 8: lp += (0.02f + 0.9f * t * t) * (x - lp); w[i] = lp * (0.5f + t); break;
                case 9: w[i] = (i / juce::jmax (1, beat / 4)) % 2 == 0 ? x : 0.0f; break;
                case 10: { int g = juce::jmin (len, (int) (sr * 0.08)); w[i] = shifted (d, g, i % g, 1.0, g); } break;
                case 11: w[i] = shifted (d, len, i, 1.0 + 0.4 * std::sin (i * 6.2831853 * 5.0 / sr), (int) (sr * 0.04)); break;
                default: break;
            }
        }

        if (s.fx != 0 && s.fx != 1)
            for (int i = 0; i < len; ++i)
            {
                float m = juce::jmin (1.0f, (float) i / fade, (float) (len - i) / fade);
                o[s.a + i] = in[i] + m * (w[i] - in[i]);
            }

        if (s.fx == 0) // Eco ping-pong sincronizado
        {
            float gain = 0.55f;
            for (int r = 1; r <= 5; ++r, gain *= 0.6f)
                for (int i = 0, p = s.a + r * beat / 2; i < len && p + i < total; ++i)
                    o[p + i] += d[i] * gain * ((r % 2) == c ? 1.0f : 0.3f);
        }

        if (s.fx == 1) // Reverb invertida que termina donde empieza el trazo
        {
            juce::Reverb rv; rv.setSampleRate (sr);
            rv.setParameters ({ 0.85f, 0.4f, 1.0f, 0.0f, 1.0f, 0.0f });
            std::vector<float> t ((size_t) (beat * 2), 0.0f);
            for (int i = 0; i < (int) t.size() && i < len; ++i) t[i] = d[len - 1 - i];
            rv.processMono (t.data(), (int) t.size());
            for (int i = 0; i < (int) t.size(); ++i)
                if (int p = s.a - 1 - i; p >= 0) o[p] += 0.6f * t[i];
        }
    }
}

class Proc : public juce::AudioProcessor
{
public:
    Proc() : AudioProcessor (BusesProperties().withInput ("In", juce::AudioChannelSet::stereo())
                                              .withOutput ("Out", juce::AudioChannelSet::stereo())) {}
    Buf dry, wet; double fileSr = 44100, hostSr = 44100, pos = 0;
    std::atomic<double> bpm { 120 }; std::atomic<bool> playing { false };
    std::vector<Stroke> strokes, redo; juce::SpinLock lock;
    Buf rec; int recLen = 0; std::atomic<bool> recording { false }; std::atomic<double> shown { 0 };

    void startRec()
    {
        playing = false;
        Buf b (2, (int) (hostSr * 180)); b.clear();
        const juce::SpinLock::ScopedLockType l (lock);
        std::swap (rec, b); recLen = 0; recording = true;
    }
    void stopRec()
    {
        { const juce::SpinLock::ScopedLockType l (lock); recording = false; }
        if (recLen < 2) return;
        dry.setSize (2, recLen);
        for (int c = 0; c < 2; ++c) dry.copyFrom (c, 0, rec, c, 0, recLen);
        fileSr = hostSr; strokes.clear(); redo.clear(); render();
    }

    bool load (const juce::File& f)
    {
        juce::AudioFormatManager fm; fm.registerBasicFormats();
        std::unique_ptr<juce::AudioFormatReader> r (fm.createReaderFor (f));
        if (r == nullptr || r->lengthInSamples < 2 || r->lengthInSamples > r->sampleRate * 600) return false;
        playing = false;
        dry.setSize (2, (int) r->lengthInSamples);
        r->read (&dry, 0, dry.getNumSamples(), 0, true, true);
        fileSr = r->sampleRate; strokes.clear(); redo.clear(); render();
        return true;
    }
    void render()
    {
        Buf b (dry);
        for (auto& s : strokes) apply (b, s, fileSr, bpm.load());
        const juce::SpinLock::ScopedLockType l (lock);
        std::swap (wet, b);
    }
    void processBlock (Buf& buf, juce::MidiBuffer&) override
    {
        if (auto* ph = getPlayHead())
            if (auto p = ph->getPosition())
                if (auto t = p->getBpm()) bpm = *t;
        const juce::SpinLock::ScopedTryLockType l (lock);
        if (! l.isLocked()) return;
        if (recording)
        {
            bool rolling = true; // graba solo mientras FL Studio reproduce
            if (auto* ph = getPlayHead()) if (auto p = ph->getPosition()) rolling = p->getIsPlaying();
            const int n = juce::jmin (buf.getNumSamples(), rec.getNumSamples() - recLen);
            if (rolling && n > 0 && buf.getNumChannels() > 0)
            {
                for (int c = 0; c < 2; ++c) rec.copyFrom (c, recLen, buf, juce::jmin (c, buf.getNumChannels() - 1), 0, n);
                recLen += n;
            }
            return;
        }
        if (! playing) return;
        for (int i = 0; i < buf.getNumSamples(); ++i, pos += fileSr / hostSr)
        {
            if (pos >= wet.getNumSamples() - 1) { playing = false; break; }
            for (int c = 0; c < buf.getNumChannels(); ++c)
                buf.setSample (c, i, at (wet.getReadPointer (juce::jmin (c, 1)), wet.getNumSamples(), pos));
        }
        shown = pos;
    }
    void prepareToPlay (double sr, int) override { hostSr = sr; }
    void releaseResources() override {}
    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "paintvocal"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}
    void getStateInformation (juce::MemoryBlock&) override {}
    void setStateInformation (const void*, int) override {}
};

static const juce::Colour pink (0xffff4fa3), blue (0xff38bdf8), night (0xff17123a);

struct Retro : juce::LookAndFeel_V4
{
    void drawButtonBackground (juce::Graphics& g, juce::Button& b, const juce::Colour&, bool over, bool down) override
    {
        auto r = b.getLocalBounds().toFloat().reduced (2.0f);
        g.setGradientFill ({ pink, r.getX(), r.getY(), blue, r.getRight(), r.getBottom(), false });
        g.setOpacity (down ? 1.0f : over ? 0.9f : 0.75f);
        g.fillRoundedRectangle (r, r.getHeight() / 2);
        g.setColour (juce::Colours::white); g.drawRoundedRectangle (r, r.getHeight() / 2, 1.5f);
    }
};

class Editor : public juce::AudioProcessorEditor, public juce::FileDragAndDropTarget,
               public juce::DragAndDropContainer, private juce::Timer
{
public:
    explicit Editor (Proc& pr) : AudioProcessorEditor (pr), p (pr)
    {
        setLookAndFeel (&look);
        juce::TextButton* b[] = { &open, &record, &play, &undo, &redo, &all };
        for (auto* x : b) addAndMakeVisible (x);
        open.onClick = [this] {
            chooser = std::make_unique<juce::FileChooser> ("Abrir voz", juce::File(), "*.wav;*.aif;*.aiff;*.flac");
            juce::Component::SafePointer<Editor> safe (this);
            const int flags = juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles;
            chooser->launchAsync (flags, [safe] (const juce::FileChooser& c)
            {
                if (auto* ed = safe.getComponent()) ed->loadFile (c.getResult());
            });
        };
        record.onClick = [this] {
            if (p.recording) { p.stopRec(); resetView(); } else p.startRec();
            record.setButtonText (p.recording ? "Parar" : "Grabar"); repaint();
        };
        play.onClick = [this] {
            const juce::SpinLock::ScopedLockType l (p.lock);
            p.pos = viewStart; p.shown = viewStart; p.playing = ! p.playing;
        };
        undo.onClick = [this] { move (p.strokes, p.redo); };
        redo.onClick = [this] { move (p.redo, p.strokes); };
        all.onClick = [this] { resetView(); repaint(); };
        resetView();
        setSize (860, 520);
        startTimerHz (30);
    }
    ~Editor() override { setLookAndFeel (nullptr); }
    void resized() override
    {
        juce::TextButton* b[] = { &open, &record, &play, &undo, &redo, &all };
        for (int i = 0; i < 6; ++i) b[i]->setBounds (232 + i * 102, 20, 98, 36);
    }
    void paint (juce::Graphics& g) override
    {
        g.setGradientFill ({ night, 0, 0, juce::Colour (0xff3b1656), 0, 520, false }); g.fillAll();
        for (int i = 0; i < 4; ++i) // circulos retro
        {
            g.setColour ((i % 2 ? blue : pink).withAlpha (0.10f));
            g.drawEllipse (660.0f - i * 40, 370.0f - i * 40, 240.0f + i * 80, 240.0f + i * 80, 14.0f);
        }
        g.setColour (pink); g.fillEllipse (12, 10, 56, 56);
        juce::Path handle, tip;
        handle.addLineSegment ({ 56.0f, 20.0f, 40.0f, 36.0f }, 7.0f);
        tip.startNewSubPath (36, 32); tip.lineTo (44, 40); tip.quadraticTo (38, 56, 20, 54);
        tip.quadraticTo (32, 46, 36, 32); tip.closeSubPath();
        g.setColour (juce::Colours::white); g.fillPath (handle);
        g.setColour (juce::Colour (0xff1d4ed8)); g.fillPath (tip);
        g.setColour (blue); g.setFont (28.0f);
        g.drawText ("paintvocal", 76, 22, 150, 32, juce::Justification::centredLeft);

        g.setFont (12.0f);
        for (int i = 0; i < 12; ++i)
        {
            auto r = brush (i).toFloat();
            g.setColour (juce::Colour (colours[i])); g.fillEllipse (r.reduced (i == fx ? 0.0f : 7.0f));
            if (i == fx) { g.setColour (juce::Colours::white); g.drawEllipse (r, 3.0f); }
            g.setColour (juce::Colours::white);
            g.drawText (names[i], brush (i).translated (0, 52).expanded (10, 0).withHeight (52), juce::Justification::centredTop);
        }

        g.setColour (juce::Colour (0xff0d0a24)); g.fillRoundedRectangle (wave.toFloat(), 22.0f);
        const int n = p.dry.getNumSamples();
        if (n == 0 || p.recording)
        {
            g.setColour (pink); g.setFont (18.0f);
            g.drawText (p.recording ? "Grabando: dale Play en FL Studio y pulsa Parar al terminar"
                                    : "Arrastra una voz, pulsa Abrir o graba desde FL Studio", wave, juce::Justification::centred);
        }
        else
        {
            juce::Graphics::ScopedSaveState save (g);
            g.reduceClipRegion (wave.reduced (6, 4));
            for (auto& s : p.strokes) block (g, s.a, s.b, s.fx, 0.4f);
            if (dragging) block (g, juce::jmin (from, to), juce::jmax (from, to), fx, 0.65f);
            const double per = viewLen / wave.getWidth();
            for (int x = 0; x < wave.getWidth(); ++x)
            {
                const int a = juce::jlimit (0, n - 1, (int) (viewStart + x * per));
                const float m = p.dry.getMagnitude (0, a, juce::jlimit (1, n - a, (int) per));
                g.setColour (blue.interpolatedWith (pink, (float) x / wave.getWidth()));
                g.drawVerticalLine (wave.getX() + x, wave.getCentreY() - m * 110, wave.getCentreY() + m * 110 + 1);
            }
            if (p.playing) { g.setColour (juce::Colours::white); g.fillRect (toX ((int) p.shown.load()), wave.getY(), 2, wave.getHeight()); }
        }

        g.setColour (pink); g.fillEllipse (handleArea.toFloat());
        g.setColour (juce::Colours::white); g.drawEllipse (handleArea.toFloat(), 2.0f); g.setFont (13.0f);
        g.drawText ("AL DAW", handleArea, juce::Justification::centred);
        g.drawText ("Rueda: zoom  |  Mayus + rueda: moverte  |  Clic derecho: borrar  |  Arrastra AL DAW a la playlist",
                    20, 470, 720, 30, juce::Justification::centredLeft);
    }
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& w) override
    {
        const int n = p.dry.getNumSamples();
        if (n == 0) return;
        if (e.mods.isShiftDown() || std::abs (w.deltaX) > std::abs (w.deltaY))
            viewStart -= (std::abs (w.deltaX) > std::abs (w.deltaY) ? w.deltaX : w.deltaY) * viewLen * 0.4;
        else
        {
            const double k = juce::jlimit (0.0, 1.0, (double) (e.x - wave.getX()) / wave.getWidth());
            const double anchor = viewStart + k * viewLen;
            viewLen = juce::jlimit (juce::jmin ((double) n, p.fileSr * 0.25), (double) n, viewLen * (w.deltaY > 0 ? 0.8 : 1.25));
            viewStart = anchor - k * viewLen;
        }
        viewStart = juce::jlimit (0.0, juce::jmax (0.0, n - viewLen), viewStart);
        repaint();
    }
    void mouseDown (const juce::MouseEvent& e) override
    {
        exporting = false;
        for (int i = 0; i < 12; ++i) if (brush (i).contains (e.getPosition())) { fx = i; repaint(); return; }
        if (p.recording || ! wave.contains (e.getPosition()) || p.dry.getNumSamples() == 0) return;
        const int s = toSample (e.x, false);
        if (e.mods.isRightButtonDown())
        {
            for (int i = (int) p.strokes.size(); --i >= 0;)
                if (s >= p.strokes[i].a && s <= p.strokes[i].b)
                { p.strokes.erase (p.strokes.begin() + i); p.render(); break; }
        }
        else { from = to = toSample (e.x, true); dragging = true; }
        repaint();
    }
    void mouseDrag (const juce::MouseEvent& e) override
    {
        if (dragging) { to = toSample (e.x, true); repaint(); }
        else if (! exporting && handleArea.contains (e.getMouseDownPosition()) && e.getDistanceFromDragStart() > 5)
        {
            exporting = true;
            const auto f = writeWav();
            if (f.existsAsFile()) performExternalDragDropOfFiles ({ f.getFullPathName() }, false, this);
        }
    }
    void mouseUp (const juce::MouseEvent&) override
    {
        if (! dragging) return;
        dragging = false;
        if (from != to) { p.strokes.push_back ({ juce::jmin (from, to), juce::jmax (from, to), fx }); p.redo.clear(); p.render(); }
        repaint();
    }
    bool isInterestedInFileDrag (const juce::StringArray&) override { return ! exporting; }
    void filesDropped (const juce::StringArray& f, int, int) override { loadFile (juce::File (f[0])); }

private:
    void loadFile (const juce::File& f) { if (! p.recording && p.load (f)) resetView(); repaint(); }
    void resetView() { viewStart = 0; viewLen = juce::jmax (1, p.dry.getNumSamples()); }
    void timerCallback() override
    {
        if (p.playing)
        {
            const double at_ = p.shown.load();
            if (at_ > viewStart + viewLen || at_ < viewStart) // la vista sigue a la cancion
                viewStart = juce::jlimit (0.0, juce::jmax (0.0, p.dry.getNumSamples() - viewLen), at_);
        }
        repaint();
    }
    juce::Rectangle<int> brush (int i) const { return { 30 + i * 68, 82, 46, 46 }; }
    int toSample (int x, bool snap) const // ajuste a corcheas; Alt para pintar libre
    {
        const int n = p.dry.getNumSamples();
        double s = viewStart + (double) (x - wave.getX()) / wave.getWidth() * viewLen;
        const double step = p.fileSr * 30.0 / p.bpm.load();
        if (snap && ! juce::ModifierKeys::currentModifiers.isAltDown()) s = std::round (s / step) * step;
        return juce::jlimit (0, n, (int) s);
    }
    int toX (int s) const { return wave.getX() + (int) ((s - viewStart) / viewLen * wave.getWidth()); }
    void block (juce::Graphics& g, int a, int b, int f, float alpha) const
    {
        g.setColour (juce::Colour (colours[f]).withAlpha (alpha));
        g.fillRect (toX (a), wave.getY(), toX (b) - toX (a), wave.getHeight());
    }
    void move (std::vector<Stroke>& a, std::vector<Stroke>& b)
    {
        if (a.empty()) return;
        b.push_back (a.back()); a.pop_back(); p.render(); repaint();
    }
    juce::File writeWav()
    {
        if (p.wet.getNumSamples() == 0) return {};
        auto f = juce::File::getSpecialLocation (juce::File::userMusicDirectory)
                   .getChildFile ("paintvocal_" + juce::String (juce::Time::currentTimeMillis()) + ".wav");
        juce::WavAudioFormat fmt;
        auto stream = f.createOutputStream();
        if (stream == nullptr) return {};
        std::unique_ptr<juce::AudioFormatWriter> w (fmt.createWriterFor (stream.get(), p.fileSr, 2, 24, {}, 0));
        if (w == nullptr) return {};
        stream.release();
        w->writeFromAudioSampleBuffer (p.wet, 0, p.wet.getNumSamples());
        w.reset();
        return f;
    }
    Proc& p; Retro look; int fx = 0, from = 0, to = 0; bool dragging = false, exporting = false;
    double viewStart = 0, viewLen = 1;
    const juce::Rectangle<int> wave { 20, 180, 820, 280 }, handleArea { 764, 468, 76, 44 };
    juce::TextButton open { "Abrir" }, record { "Grabar" }, play { "Play/Stop" }, undo { "Deshacer" }, redo { "Rehacer" }, all { "Ver todo" };
    std::unique_ptr<juce::FileChooser> chooser;
};

juce::AudioProcessorEditor* Proc::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
