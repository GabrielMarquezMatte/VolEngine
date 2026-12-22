// Runs a fuzz target over a folder of saved inputs, with any compiler: replay <folder>. Each file is named on
// stderr before it runs, so that the last name printed is the input that failed. Exits 2 when there is
// nothing to run.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <system_error>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size);

namespace
{

std::vector<std::filesystem::path> files_of(const std::filesystem::path& folder)
{
    std::vector<std::filesystem::path> files;
    std::error_code error;
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(folder, error))
    {
        if (entry.is_regular_file())
        {
            files.push_back(entry.path());
        }
    }
    std::ranges::sort(files);
    return files;
}

void replay(const std::filesystem::path& file)
{
    std::cerr << file.filename().string() << std::endl;
    std::ifstream stream(file, std::ios::binary);
    const std::vector<char> content{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    const std::vector<std::uint8_t> bytes(content.begin(), content.end());
    LLVMFuzzerTestOneInput(bytes.data(), bytes.size());
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::cerr << "usage: replay <folder>\n";
        return 2;
    }
    const std::vector<std::filesystem::path> files = files_of(argv[1]);
    if (files.empty())
    {
        std::cerr << "no input in " << argv[1] << '\n';
        return 2;
    }
    std::ranges::for_each(files, replay);
    std::cout << "replayed " << files.size() << " inputs\n";
    return 0;
}
