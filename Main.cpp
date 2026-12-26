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
        if (! playing || ! l.isLocked()) return;
        for (int i = 0; i < buf.getNumSamples(); ++i, pos += fileSr / hostSr)
        {
            if (pos >= wet.getNumSamples() - 1) { playing = false; break; }
            for (int c = 0; c < buf.getNumChannels(); ++c)
                buf.setSample (c, i, at (wet.getReadPointer (juce::jmin (c, 1)), wet.getNumSamples(), pos));
        }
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

class Editor : public juce::AudioProcessorEditor, public juce::FileDragAndDropTarget,
               public juce::DragAndDropContainer
{
public:
    explicit Editor (Proc& pr) : AudioProcessorEditor (pr), p (pr)
    {
        juce::TextButton* b[] = { &open, &play, &undo, &redo, &save };
        for (auto* x : b) addAndMakeVisible (x);
        open.onClick = [this] {
            chooser = std::make_unique<juce::FileChooser> ("Abrir voz", juce::File(), "*.wav;*.aif;*.aiff;*.flac");
            juce::Component::SafePointer<Editor> safe (this);
            const int flags = juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles;
            chooser->launchAsync (flags, [safe] (const juce::FileChooser& c)
            {
                if (auto* ed = safe.getComponent()) { ed->p.load (c.getResult()); ed->repaint(); }
            });
        };
        play.onClick = [this] { const juce::SpinLock::ScopedLockType l (p.lock); p.pos = 0; p.playing = ! p.playing; };
        undo.onClick = [this] { move (p.strokes, p.redo); };
        redo.onClick = [this] { move (p.redo, p.strokes); };
        save.onClick = [this] { exportWav(); };
        setSize (760, 420);
    }
    void resized() override
    {
        juce::TextButton* b[] = { &open, &play, &undo, &redo, &save };
        for (int i = 0; i < 5; ++i) b[i]->setBounds (220 + i * 106, 14, 100, 30);
    }
    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff101522));
        juce::Path handle, tip; // logo: pincel azul
        handle.addLineSegment ({ 46.0f, 12.0f, 28.0f, 30.0f }, 7.0f);
        tip.startNewSubPath (24, 26); tip.lineTo (32, 34); tip.quadraticTo (26, 48, 10, 46);
        tip.quadraticTo (20, 40, 24, 26); tip.closeSubPath();
        g.setColour (juce::Colour (0xff93c5fd)); g.fillPath (handle);
        g.setColour (juce::Colour (0xff2563eb)); g.fillPath (tip);
        g.setColour (juce::Colours::white); g.setFont (26.0f);
        g.drawText ("paintvocal", 56, 14, 150, 30, juce::Justification::centredLeft);

        g.setFont (14.0f);
        for (int i = 0; i < 12; ++i)
        {
            auto r = brush (i);
            g.setColour (juce::Colour (colours[i]).withAlpha (i == fx ? 1.0f : 0.35f));
            g.fillRoundedRectangle (r.toFloat(), 5.0f);
            g.setColour (juce::Colours::black); g.drawText (names[i], r, juce::Justification::centred);
        }

        g.setColour (juce::Colour (0xff1b2336)); g.fillRect (wave);
        const int n = p.dry.getNumSamples();
        if (n == 0)
        {
            g.setColour (juce::Colours::grey);
            g.drawText ("Arrastra un WAV aqui o pulsa Abrir", wave, juce::Justification::centred);
            return;
        }
        for (auto& s : p.strokes)
        {
            g.setColour (juce::Colour (colours[s.fx]).withAlpha (0.4f));
            g.fillRect (toX (s.a), wave.getY(), toX (s.b) - toX (s.a), wave.getHeight());
        }
        if (dragging)
        {
            g.setColour (juce::Colour (colours[fx]).withAlpha (0.6f));
            g.fillRect (toX (juce::jmin (from, to)), wave.getY(), std::abs (toX (to) - toX (from)), wave.getHeight());
        }
        g.setColour (juce::Colour (0xff60a5fa));
        for (int x = 0; x < wave.getWidth(); ++x)
        {
            const int a = (int) ((juce::int64) x * n / wave.getWidth());
            const float m = p.dry.getMagnitude (0, a, juce::jmax (1, juce::jmin (n - a, n / wave.getWidth())));
            g.drawVerticalLine (wave.getX() + x, wave.getCentreY() - m * 90, wave.getCentreY() + m * 90 + 1);
        }
    }
    void mouseDown (const juce::MouseEvent& e) override
    {
        for (int i = 0; i < 12; ++i) if (brush (i).contains (e.getPosition())) { fx = i; repaint(); return; }
        if (! wave.contains (e.getPosition()) || p.dry.getNumSamples() == 0) return;
        const int s = toSample (e.x);
        if (e.mods.isRightButtonDown())
        {
            for (int i = (int) p.strokes.size(); --i >= 0;)
                if (s >= p.strokes[i].a && s <= p.strokes[i].b)
                { p.strokes.erase (p.strokes.begin() + i); p.render(); break; }
        }
        else { from = to = s; dragging = true; }
        repaint();
    }
    void mouseDrag (const juce::MouseEvent& e) override { if (dragging) { to = toSample (e.x); repaint(); } }
    void mouseUp (const juce::MouseEvent&) override
    {
        if (! dragging) return;
        dragging = false;
        if (from != to) { p.strokes.push_back ({ juce::jmin (from, to), juce::jmax (from, to), fx }); p.redo.clear(); p.render(); }
        repaint();
    }
    bool isInterestedInFileDrag (const juce::StringArray&) override { return true; }
    void filesDropped (const juce::StringArray& f, int, int) override { p.load (juce::File (f[0])); repaint(); }

private:
    juce::Rectangle<int> brush (int i) const { return { 14 + (i % 6) * 123, 60 + (i / 6) * 34, 117, 28 }; }
    int toSample (int x) const // ajuste a corcheas
    {
        const int n = p.dry.getNumSamples();
        const double step = p.fileSr * 30.0 / p.bpm.load();
        const double s = (double) (x - wave.getX()) / wave.getWidth() * n;
        return juce::jlimit (0, n, (int) (std::round (s / step) * step));
    }
    int toX (int s) const { return wave.getX() + (int) ((juce::int64) s * wave.getWidth() / juce::jmax (1, p.dry.getNumSamples())); }
    void move (std::vector<Stroke>& a, std::vector<Stroke>& b)
    {
        if (a.empty()) return;
        b.push_back (a.back()); a.pop_back(); p.render(); repaint();
    }
    void exportWav() // guarda y permite arrastrar a la playlist
    {
        if (p.wet.getNumSamples() == 0) return;
        auto f = juce::File::getSpecialLocation (juce::File::userMusicDirectory)
                   .getChildFile ("paintvocal_" + juce::String (juce::Time::currentTimeMillis()) + ".wav");
        juce::WavAudioFormat fmt;
        auto stream = f.createOutputStream();
        if (stream == nullptr) return;
        std::unique_ptr<juce::AudioFormatWriter> w (fmt.createWriterFor (stream.get(), p.fileSr, 2, 24, {}, 0));
        if (w == nullptr) return;
        stream.release();
        w->writeFromAudioSampleBuffer (p.wet, 0, p.wet.getNumSamples());
        w.reset();
        juce::AlertWindow::showMessageBoxAsync (juce::MessageBoxIconType::InfoIcon, "WAV guardado", f.getFullPathName());
        f.revealToUser();
    }
    Proc& p; int fx = 0, from = 0, to = 0; bool dragging = false;
    juce::Rectangle<int> wave { 14, 134, 732, 270 };
    juce::TextButton open { "Abrir" }, play { "Play/Stop" }, undo { "Deshacer" }, redo { "Rehacer" }, save { "Exportar" };
    std::unique_ptr<juce::FileChooser> chooser;
};

juce::AudioProcessorEditor* Proc::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
