// TenseBots command line: predict, train or inspect.
#include "inference.h"
#include "trainer.h"

static const string MODEL = "models/model.bin";
static const string DATASET = "data/tensebots_intent_500.csv";

static void inspect_model(const string& path)
{
    load_model model(path);
    model.load_Model();
    cout << "Architecture: "      << model.architecture << endl;
    cout << "Epoch: "             << model.epoch << endl;
    cout << "Training Loss: "     << model.train_loss << endl;
    cout << "Training Accuracy: " << model.train_accuracy << endl;
    cout << "Tensor Count: "      << model.tensors.size() << endl;
    cout << "Vocabulary Size: "   << model.vocabulary.size() << endl;
    cout << setprecision(17);
    cout << "First Weight: "      << model.tensors.at("fwd.Wr")(0,0) << endl;
}

// Reads one request from stdin and prints its confidence and label.
static void predict(const string& path)
{
    Embeddings e1;
    BIGRU fwd(32, 16);
    BIGRU bwd(32, 16);
    Denselayer D(6, 64);
    Softmax S;
    load_model model(path);
    model.load_parameters(path, e1, fwd, bwd, D);

    IX I(32, 16);
    string userinput;
    getline(cin, userinput);
    string intent = I.inference(
        userinput, e1.vocabulary, e1.labelVocab, e1.embeddingTable, fwd, bwd, D, S);
    cout << "The final class label is : " << intent << endl;
}

static int parse_epochs(const string& count)
{
    int epochs = 0;
    auto parsed = from_chars(count.data(), count.data()+count.size(), epochs);
    if (parsed.ec != errc{} || parsed.ptr != count.data()+count.size() || epochs < 1)
        throw runtime_error("Expected positive integer epoch count");
    return epochs;
}

int main(int argc, char** argv)
try {
    const string mode = argc > 1 ? argv[1] : "--predict";

    if (mode == "--predict" && argc <= 3) {
        predict(argc == 3 ? argv[2] : MODEL);
        return 0;
    }
    if (mode == "--load" && argc <= 3) {
        inspect_model(argc == 3 ? argv[2] : MODEL);
        return 0;
    }
    if (mode == "--train" && argc <= 5) {
        const string dataset = argc > 2 ? argv[2] : DATASET;
        const int epochs = parse_epochs(argc > 3 ? argv[3] : "1000");
        const string output = argc > 4 ? argv[4] : "models/trained.bin";
        if (filesystem::exists(output) && filesystem::equivalent(dataset, output))
            throw runtime_error("Output would overwrite dataset");
        if (int failed = train(dataset, epochs, output)) return failed;
        inspect_model(output);
        return 0;
    }
    throw runtime_error("Usage: tensebots [--predict [model.bin]] | --load [model.bin] | "
                        "--train [CSV [epochs [output.bin]]]");
}
catch (const exception& e) {
    cerr << "TenseBots failed: " << e.what() << '\n';
    return 1;
}
