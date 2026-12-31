#pragma once
// TSNB v1 checkpoints: model_checkpoint writes them, load_model reads them.
#include "digest.h"
#include "embeddings.h"
#include "gru.h"
#include "layers.h"

// Write beside the destination so a failed save preserves the last checkpoint.
struct TemporaryFile {
    string path;
    explicit TemporaryFile(const string& target) : path(target + ".tmp.XXXXXX") {
        int fd = mkstemp(path.data());
        if (fd == -1) throw runtime_error("Cannot create temporary file for " + target);
        close(fd);
    }
    ~TemporaryFile() { if (!path.empty()) std::remove(path.c_str()); }
};
//***************************************************************************************************************************************************************************
class model_checkpoint {


public:
string filepath;

model_checkpoint(string fp)
{
  filepath=fp;
}

void save_fileheader(ofstream& file){
 char magicnumber[4]={'T','S','N','B'};
 uint32_t format_version=1;
 string model_version="v0.1.0";
 uint32_t length = model_version.size();
 uint64_t timestamp=std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
 uint32_t tensor_count=21;
 uint8_t data_type = 1;
 uint8_t storage_order=1;
    file.write(magicnumber, sizeof(magicnumber));
    file.write(reinterpret_cast<const char*>(&format_version),sizeof(format_version));
    file.write(reinterpret_cast<const char*>(&length),sizeof(length));
    file.write(model_version.data(), length);
    file.write(reinterpret_cast<const char*>(&timestamp),sizeof(timestamp));
    file.write(reinterpret_cast<const char*>(&tensor_count),sizeof(tensor_count));
    file.write(reinterpret_cast<const char*>(&data_type),sizeof(data_type));
    file.write(reinterpret_cast<const char*>(&storage_order),sizeof(storage_order));
}

void save_architecture_metadata(ofstream& file,uint32_t embedding_dim,uint32_t hidden_dim,uint32_t num_directions,uint32_t num_layers,uint32_t dense_input_dim,uint32_t num_classes,uint32_t vocabulary_size,uint32_t max_sequence_length)
{ 
   string architecture="BiGRU";
   uint32_t length = architecture.size();
   file.write(reinterpret_cast<const char*>(&length),sizeof(length));
   file.write(architecture.data(), length);
   file.write(reinterpret_cast<const char*>(&embedding_dim),sizeof(embedding_dim));
   file.write(reinterpret_cast<const char*>(&hidden_dim),sizeof(hidden_dim));
   file.write(reinterpret_cast<const char*>(&num_directions),sizeof(num_directions)); 
   file.write(reinterpret_cast<const char*>(&num_layers),sizeof(num_layers));
   file.write(reinterpret_cast<const char*>(&dense_input_dim),sizeof(dense_input_dim));
   file.write(reinterpret_cast<const char*>(&num_classes),sizeof(num_classes));
   file.write(reinterpret_cast<const char*>(&vocabulary_size),sizeof(vocabulary_size));
   file.write(reinterpret_cast<const char*>(&max_sequence_length),sizeof(max_sequence_length));

}

void save_training_metadata(
    ofstream& file,
    uint32_t epoch,
    double learning_rate,
    double train_loss,
    double train_accuracy,
    optional<double> validation_loss,
    optional<double> validation_accuracy,
    double clipping_threshold,
    const string& optimizer,
    uint32_t batch_size,
    uint64_t random_seed,
    const string& dataset_fingerprint,
    const string& git_commit)
{
    file.write(reinterpret_cast<const char*>(&epoch),
               sizeof(epoch));

    file.write(reinterpret_cast<const char*>(&learning_rate),
               sizeof(learning_rate));

    file.write(reinterpret_cast<const char*>(&train_loss),
               sizeof(train_loss));

    file.write(reinterpret_cast<const char*>(&train_accuracy),
               sizeof(train_accuracy));

    uint8_t has_loss = validation_loss.has_value();
    file.write(reinterpret_cast<const char*>(&has_loss),
               sizeof(has_loss));

    if(has_loss){
        file.write(reinterpret_cast<const char*>(&validation_loss.value()),
                   sizeof(double));
    }

    uint8_t has_accuracy = validation_accuracy.has_value();
    file.write(reinterpret_cast<const char*>(&has_accuracy),
               sizeof(has_accuracy));

    if(has_accuracy){
        file.write(reinterpret_cast<const char*>(&validation_accuracy.value()),
                   sizeof(double));
    }

    file.write(reinterpret_cast<const char*>(&clipping_threshold),
               sizeof(clipping_threshold));

    uint32_t length = optimizer.size();

    file.write(reinterpret_cast<const char*>(&length), sizeof(length));
    file.write(optimizer.data(), length);

    file.write(reinterpret_cast<const char*>(&batch_size),
               sizeof(batch_size));

    file.write(reinterpret_cast<const char*>(&random_seed),
               sizeof(random_seed));

    length = dataset_fingerprint.size();

    file.write(reinterpret_cast<const char*>(&length), sizeof(length));
    file.write(dataset_fingerprint.data(), length);

    length = git_commit.size();

    file.write(reinterpret_cast<const char*>(&length), sizeof(length));
    file.write(git_commit.data(), length);
}
void save_tensors(
    ofstream& file,
    const string& name,
    const Eigen::MatrixXd& tensor)
{
    uint32_t name_length = name.size();
    uint32_t rows = tensor.rows();
    uint32_t cols = tensor.cols();
    uint64_t data_size = tensor.size() * sizeof(double);

    file.write(reinterpret_cast<const char*>(&name_length),
               sizeof(name_length));

    file.write(name.data(), name_length);

    file.write(reinterpret_cast<const char*>(&rows),
               sizeof(rows));

    file.write(reinterpret_cast<const char*>(&cols),
               sizeof(cols));

    file.write(reinterpret_cast<const char*>(&data_size),
               sizeof(data_size));

    file.write(reinterpret_cast<const char*>(tensor.data()),
               data_size);
}
void save_tokenpreprocessing(
    ofstream& file,
    const unordered_map<string,int>& vocabulary,
    const unordered_map<string,int>& labelVocab,
    uint32_t padding_token_id,
    uint32_t unknown_token_id,
    const string& padding_direction,
    const string& truncation_policy,
    const string& normalization_rules,
    const string& tokenizer_version)
{
    uint32_t vocabulary_size = vocabulary.size();

    file.write(reinterpret_cast<const char*>(&vocabulary_size),
               sizeof(vocabulary_size));

    for(const auto& it : vocabulary){
        uint32_t length = it.first.size();
        uint32_t id = it.second;

        file.write(reinterpret_cast<const char*>(&length),
                   sizeof(length));

        file.write(it.first.data(), length);

        file.write(reinterpret_cast<const char*>(&id),
                   sizeof(id));
    }

    uint32_t label_size = labelVocab.size();

    file.write(reinterpret_cast<const char*>(&label_size),
               sizeof(label_size));

    for(const auto& it : labelVocab){
        uint32_t length = it.first.size();
        uint32_t id = it.second;

        file.write(reinterpret_cast<const char*>(&length),
                   sizeof(length));

        file.write(it.first.data(), length);

        file.write(reinterpret_cast<const char*>(&id),
                   sizeof(id));
    }

    file.write(reinterpret_cast<const char*>(&padding_token_id),
               sizeof(padding_token_id));

    file.write(reinterpret_cast<const char*>(&unknown_token_id),
               sizeof(unknown_token_id));

    uint32_t length = padding_direction.size();
    file.write(reinterpret_cast<const char*>(&length), sizeof(length));
    file.write(padding_direction.data(), length);
    length = truncation_policy.size();
    file.write(reinterpret_cast<const char*>(&length), sizeof(length));
    file.write(truncation_policy.data(), length);
    length = normalization_rules.size();

    file.write(reinterpret_cast<const char*>(&length), sizeof(length));
    file.write(normalization_rules.data(), length);

    length = tokenizer_version.size();

    file.write(reinterpret_cast<const char*>(&length), sizeof(length));
    file.write(tokenizer_version.data(), length);
}


void save_integrity(
    ofstream& file,
    const array<unsigned char,32>& checksum)
{
    file.write(reinterpret_cast<const char*>(checksum.data()),
               checksum.size());
}

void save_model(
    const Embeddings& e1,
    const BIGRU& fwd,
    const BIGRU& bwd,
    const Denselayer& D,
    uint32_t epoch,
    double learning_rate,
    double train_loss,
    double train_accuracy,
    optional<double> validation_loss,
    optional<double> validation_accuracy,
    double clipping_threshold,
    const string& optimizer,
    uint32_t batch_size,
    uint64_t random_seed,
    const string& dataset_fingerprint,
    const string& git_commit,
    uint32_t padding_token_id,
    uint32_t unknown_token_id,
    const string& padding_direction,
    const string& truncation_policy,
    const string& normalization_rules,
    const string& tokenizer_version)
{
    TemporaryFile tmp(filepath);
    ofstream file;
    file.exceptions(ios::failbit | ios::badbit);
    file.open(tmp.path, ios::binary | ios::trunc);
    save_fileheader(file);
    save_architecture_metadata(
        file,
        fwd.innerdim,
        fwd.outerdim,
        2,
        1,
        D.W.cols(),
        D.classes,
        e1.embeddingTable.size(),
        e1.maxl
    );
    save_training_metadata(
        file,
        epoch,
        learning_rate,
        train_loss,
        train_accuracy,
        validation_loss,
        validation_accuracy,
        clipping_threshold,
        optimizer,
        batch_size,
        random_seed,
        dataset_fingerprint,
        git_commit
    );
    save_tensors(file, "fwd.Wr", fwd.Wr);
    save_tensors(file, "fwd.Ur", fwd.Ur);
    save_tensors(file, "fwd.br", fwd.br);
    save_tensors(file, "fwd.Wz", fwd.Wz);
    save_tensors(file, "fwd.Uz", fwd.Uz);
    save_tensors(file, "fwd.bz", fwd.bz);
    save_tensors(file, "fwd.Wh", fwd.Wh);
    save_tensors(file, "fwd.Uh", fwd.Uh);
    save_tensors(file, "fwd.bh", fwd.bh);
    save_tensors(file, "bwd.Wr", bwd.Wr);
    save_tensors(file, "bwd.Ur", bwd.Ur);
    save_tensors(file, "bwd.br", bwd.br);
    save_tensors(file, "bwd.Wz", bwd.Wz);
    save_tensors(file, "bwd.Uz", bwd.Uz);
    save_tensors(file, "bwd.bz", bwd.bz);
    save_tensors(file, "bwd.Wh", bwd.Wh);
    save_tensors(file, "bwd.Uh", bwd.Uh);
    save_tensors(file, "bwd.bh", bwd.bh);
    save_tensors(file, "dense.W", D.W);
    save_tensors(file, "dense.b", D.b);
    Eigen::MatrixXd embedding_matrix(
        e1.embeddingTable.size(),
        fwd.innerdim
    );

    for(size_t i=0;i<e1.embeddingTable.size();i++){
        for(int j=0;j<fwd.innerdim;j++){
            embedding_matrix(i,j)=e1.embeddingTable[i][j];
        }
    }

    save_tensors(file, "embedding.weight", embedding_matrix);
    save_tokenpreprocessing(
        file,
        e1.vocabulary,
        e1.labelVocab,
        padding_token_id,
        unknown_token_id,
        padding_direction,
        truncation_policy,
        normalization_rules,
        tokenizer_version
    );
    file.flush();
    save_integrity(file, calculate_checksum(tmp.path));
    file.close();
    filesystem::rename(tmp.path, filepath);
    tmp.path.clear();
    cout << "Model saved successfully: " << filepath << '\n';
}

};

class load_model 
{
    
    public:
    string filepath;
    char magicnumber[4];
    uint32_t format_version;
    uint32_t model_version_length;
    string model_version;
    uint64_t timestamp;
    uint32_t tensor_count;
    uint8_t data_type;
    uint8_t storage_order;
    uint32_t architecture_length;
    string architecture;
    uint32_t embedding_dim;
    uint32_t hidden_dim;
    uint32_t num_directions;
    uint32_t num_layers;
    uint32_t dense_input_dim;
    uint32_t num_classes;
    uint32_t vocabulary_size;
    uint32_t max_sequence_length;
    uint32_t epoch;
    double learning_rate;
    double train_loss;
    double train_accuracy;
    uint8_t has_loss;
    optional<double> validation_loss;
    uint8_t has_accuracy;
    optional<double> validation_accuracy;
    double clipping_threshold;
    uint32_t optimizer_length;
    string optimizer;
    uint32_t batch_size;
    uint64_t random_seed;
    uint32_t fingerprint_length;
    string dataset_fingerprint;
    uint32_t git_commit_length;
    string git_commit;
    uint32_t vocabulary_count;
    unordered_map<string, int> vocabulary;
    uint32_t label_count;
    unordered_map<string, int> labelVocab;
    uint32_t padding_token_id;
    uint32_t unknown_token_id;
    uint32_t padding_direction_length;
    string padding_direction;
    uint32_t truncation_policy_length;
    string truncation_policy;
    uint32_t normalization_rules_length;
    string normalization_rules;
    uint32_t tokenizer_version_length;
    string tokenizer_version;
    array<unsigned char, 32> checksum;
    unordered_map<string,Eigen::MatrixXd> tensors;
    load_model(string fp) : filepath(fp) {}

void load_fileheader(ifstream& file)
{
    // Populate the members used by later sections.
    file.read(magicnumber, sizeof(magicnumber));
    file.read(reinterpret_cast<char*>(&format_version), sizeof(format_version));
    if (memcmp(magicnumber, "TSNB", 4) || format_version != 1)
        throw runtime_error("Expected TSNB v1");

    file.read(reinterpret_cast<char*>(&model_version_length), sizeof(model_version_length));
    if (model_version_length > 1048576) throw runtime_error("Invalid model_version length");
    model_version.resize(model_version_length);
    file.read(model_version.data(), model_version_length);
    file.read(reinterpret_cast<char*>(&timestamp), sizeof(timestamp));
    file.read(reinterpret_cast<char*>(&tensor_count), sizeof(tensor_count));
    file.read(reinterpret_cast<char*>(&data_type), sizeof(data_type));
    file.read(reinterpret_cast<char*>(&storage_order), sizeof(storage_order));
    if (tensor_count != 21 || data_type != 1 || storage_order != 1)
        throw runtime_error("Unsupported tensor count, dtype or storage order");
}

void load_architecture_metadata(ifstream& file)
{
    file.read(reinterpret_cast<char*>(&architecture_length), sizeof(architecture_length));

    if (architecture_length > 1048576) throw runtime_error("Invalid architecture length");
    architecture.resize(architecture_length);
    file.read(architecture.data(), architecture_length);

    file.read(reinterpret_cast<char*>(&embedding_dim), sizeof(embedding_dim));
    file.read(reinterpret_cast<char*>(&hidden_dim), sizeof(hidden_dim));
    file.read(reinterpret_cast<char*>(&num_directions), sizeof(num_directions));
    file.read(reinterpret_cast<char*>(&num_layers), sizeof(num_layers));
    file.read(reinterpret_cast<char*>(&dense_input_dim), sizeof(dense_input_dim));
    file.read(reinterpret_cast<char*>(&num_classes), sizeof(num_classes));
    file.read(reinterpret_cast<char*>(&vocabulary_size), sizeof(vocabulary_size));
    file.read(reinterpret_cast<char*>(&max_sequence_length), sizeof(max_sequence_length));
}


void load_training_metadata(ifstream& file)
{
    file.read(reinterpret_cast<char*>(&epoch), sizeof(epoch));
    file.read(reinterpret_cast<char*>(&learning_rate), sizeof(learning_rate));
    file.read(reinterpret_cast<char*>(&train_loss), sizeof(train_loss));
    file.read(reinterpret_cast<char*>(&train_accuracy), sizeof(train_accuracy));
    file.read(reinterpret_cast<char*>(&has_loss), sizeof(has_loss));
    validation_loss.reset();
    if(has_loss)
    {
        double loss;
        file.read(reinterpret_cast<char*>(&loss), sizeof(loss));
        validation_loss = loss;
    }
    file.read(reinterpret_cast<char*>(&has_accuracy), sizeof(has_accuracy));
    validation_accuracy.reset();
    if(has_accuracy)
    {
        double accuracy;
        file.read(reinterpret_cast<char*>(&accuracy), sizeof(accuracy));
        validation_accuracy = accuracy;
    }
    file.read(reinterpret_cast<char*>(&clipping_threshold), sizeof(clipping_threshold));
    file.read(reinterpret_cast<char*>(&optimizer_length), sizeof(optimizer_length));
    if (optimizer_length > 1048576) throw runtime_error("Invalid optimizer length");
    optimizer.resize(optimizer_length);
    file.read(optimizer.data(), optimizer_length);
    file.read(reinterpret_cast<char*>(&batch_size), sizeof(batch_size));
    file.read(reinterpret_cast<char*>(&random_seed), sizeof(random_seed));
    file.read(reinterpret_cast<char*>(&fingerprint_length), sizeof(fingerprint_length));
    if (fingerprint_length > 1048576) throw runtime_error("Invalid dataset_fingerprint length");
    dataset_fingerprint.resize(fingerprint_length);
    file.read(dataset_fingerprint.data(), fingerprint_length);
    file.read(reinterpret_cast<char*>(&git_commit_length), sizeof(git_commit_length));
    if (git_commit_length > 1048576) throw runtime_error("Invalid git_commit length");
    git_commit.resize(git_commit_length);
    file.read(git_commit.data(), git_commit_length);
}
void load_tensors(ifstream& file)
{
    tensors.clear();
    map<string, pair<uint32_t,uint32_t>> shapes;
    for (string prefix : {"fwd.", "bwd."})
        for (string gate : {"r", "z", "h"}) {
            shapes[prefix+"W"+gate] = {hidden_dim, embedding_dim};
            shapes[prefix+"U"+gate] = {hidden_dim, hidden_dim};
            shapes[prefix+"b"+gate] = {hidden_dim, 1};
        }
    shapes["dense.W"] = {num_classes, dense_input_dim};
    shapes["dense.b"] = {num_classes, 1};
    shapes["embedding.weight"] = {vocabulary_size, embedding_dim};
    for(uint32_t i = 0; i < tensor_count; i++)
    {
        uint32_t name_length;
        string name;
        uint32_t rows;
        uint32_t cols;
        uint64_t data_size;

        file.read(reinterpret_cast<char*>(&name_length), sizeof(name_length));

        if (name_length > 1048576) throw runtime_error("Invalid name length");
        name.resize(name_length);
        file.read(name.data(), name_length);

        file.read(reinterpret_cast<char*>(&rows), sizeof(rows));
        file.read(reinterpret_cast<char*>(&cols), sizeof(cols));
        file.read(reinterpret_cast<char*>(&data_size), sizeof(data_size));

        if(!shapes.count(name) || tensors.count(name) || shapes.at(name) != make_pair(rows, cols) ||
           rows > 1000000 || cols > 1024 ||
           data_size != uint64_t(rows) * cols * sizeof(double))
            throw runtime_error("Invalid tensor dimensions");

        Eigen::MatrixXd tensor(rows, cols);

        file.read(reinterpret_cast<char*>(tensor.data()), data_size);

        if (!tensor.allFinite()) throw runtime_error("Nonfinite tensor " + name);
        tensors[name] = std::move(tensor);
    }
}

void load_tokenpreprocessing(ifstream& file)
{
    file.read(reinterpret_cast<char*>(&vocabulary_count), sizeof(vocabulary_count));

    if (vocabulary_count != vocabulary_size - 2) throw runtime_error("Wrong vocabulary count");
    vocabulary.clear();
    labelVocab.clear();
    unordered_set<uint32_t> ids;
    for(uint32_t i = 0; i < vocabulary_count; i++)
    {
        uint32_t length;
        string token;
        uint32_t id;

        file.read(reinterpret_cast<char*>(&length), sizeof(length));

        if (length > 1048576) throw runtime_error("Invalid token length");
        token.resize(length);
        file.read(token.data(), length);

        file.read(reinterpret_cast<char*>(&id), sizeof(id));

        if (id < 2 || id >= vocabulary_size || !ids.insert(id).second ||
            !vocabulary.emplace(token, id).second) throw runtime_error("Invalid token");
    }

    file.read(reinterpret_cast<char*>(&label_count), sizeof(label_count));

    if (label_count != num_classes) throw runtime_error("Wrong label count");
    ids.clear();
    for(uint32_t i = 0; i < label_count; i++)
    {
        uint32_t length;
        string label;
        uint32_t id;
        file.read(reinterpret_cast<char*>(&length), sizeof(length));
        if (length > 1048576) throw runtime_error("Invalid label length");
        label.resize(length);
        file.read(label.data(), length);
        file.read(reinterpret_cast<char*>(&id), sizeof(id));
        if (id >= num_classes || !ids.insert(id).second ||
            !labelVocab.emplace(label, id).second) throw runtime_error("Invalid label");
    }
    file.read(reinterpret_cast<char*>(&padding_token_id), sizeof(padding_token_id));
    file.read(reinterpret_cast<char*>(&unknown_token_id), sizeof(unknown_token_id));
    file.read(reinterpret_cast<char*>(&padding_direction_length), sizeof(padding_direction_length));
    if (padding_direction_length > 1048576) throw runtime_error("Invalid padding_direction length");
    padding_direction.resize(padding_direction_length);
    file.read(padding_direction.data(), padding_direction_length);
    file.read(reinterpret_cast<char*>(&truncation_policy_length), sizeof(truncation_policy_length));
    if (truncation_policy_length > 1048576) throw runtime_error("Invalid truncation_policy length");
    truncation_policy.resize(truncation_policy_length);
    file.read(truncation_policy.data(), truncation_policy_length);
    file.read(reinterpret_cast<char*>(&normalization_rules_length), sizeof(normalization_rules_length));
    if (normalization_rules_length > 1048576) throw runtime_error("Invalid normalization_rules length");
    normalization_rules.resize(normalization_rules_length);
    file.read(normalization_rules.data(), normalization_rules_length);
    file.read(reinterpret_cast<char*>(&tokenizer_version_length), sizeof(tokenizer_version_length));
    if (tokenizer_version_length > 1048576) throw runtime_error("Invalid tokenizer_version length");
    tokenizer_version.resize(tokenizer_version_length);
    file.read(tokenizer_version.data(), tokenizer_version_length);
}
void load_integrity(ifstream& file)
{
    file.read(reinterpret_cast<char*>(checksum.data()), checksum.size());
}

void load_Model()
{
    ifstream file(filepath, ios::binary);
    if (!file) throw runtime_error("Cannot open checkpoint " + filepath);
    file.exceptions(ios::failbit | ios::badbit);
    const char* section = "checksum";
    try {
        file.seekg(0, ios::end);
        const streamoff length = file.tellg();
        if (length < 32 || length > 256*1024*1024)
            throw runtime_error("Checkpoint outside supported size range (32 bytes to 256 MiB)");
        file.seekg(0);
        vector<unsigned char> payload(length - 32);
        file.read(reinterpret_cast<char*>(payload.data()), payload.size());
        load_integrity(file);
        Sha256 sha;
        sha.update(payload.data(), payload.size());
        if (sha.finish() != checksum)
            throw runtime_error("Checkpoint checksum mismatch");
        file.seekg(0);
        section = "header";
        load_fileheader(file);
        section = "architecture";
        load_architecture_metadata(file);
        if (architecture != "BiGRU" || embedding_dim != 16 || hidden_dim != 32 ||
            num_directions != 2 || num_layers != 1 || dense_input_dim != 64 ||
            num_classes != 6 || vocabulary_size < 2 || vocabulary_size > 1000000)
            throw runtime_error("Unsupported BiGRU architecture");
        section = "training metadata";
        load_training_metadata(file);
        section = "tensors";
        load_tensors(file);
        section = "token preprocessing";
        load_tokenpreprocessing(file);
        if (file.tellg() != length - 32)
            throw runtime_error("Unexpected offset before checksum");
    } catch (const ios_base::failure& e) {
        throw runtime_error(string("Read failed in ") + section + " (" + filepath + "): " + e.what());
    }
}

void load_parameters(const string& path,
                     Embeddings& e1,
                     BIGRU& fwd,
                     BIGRU& bwd,
                     Denselayer& D)
{
    load_model model(path);
    model.load_Model();

    const auto& t = model.tensors;

    // Restore GRU parameters
    auto restore = [&](BIGRU& g, const string& prefix)
    {
        g.Wr = t.at(prefix + "Wr");
        g.Ur = t.at(prefix + "Ur");
        g.br = t.at(prefix + "br");

        g.Wz = t.at(prefix + "Wz");
        g.Uz = t.at(prefix + "Uz");
        g.bz = t.at(prefix + "bz");

        g.Wh = t.at(prefix + "Wh");
        g.Uh = t.at(prefix + "Uh");
        g.bh = t.at(prefix + "bh");
    };

    restore(fwd, "fwd.");
    restore(bwd, "bwd.");

    // Restore dense layer
    D.W = t.at("dense.W");
    D.b = t.at("dense.b");

    // Restore vocabulary
    e1.vocabulary = model.vocabulary;
    e1.labelVocab = model.labelVocab;

    // Restore embedding table
    const auto& E = t.at("embedding.weight");

    e1.embeddingTable.assign(
        E.rows(), vector<double>(E.cols())
    );

    for(Eigen::Index i = 0; i < E.rows(); ++i)
    {
        for(Eigen::Index j = 0; j < E.cols(); ++j)
        {
            e1.embeddingTable[i][j] = E(i,j);
        }
    }
}

};
